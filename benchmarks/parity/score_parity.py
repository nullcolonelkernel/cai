"""Score both sides' saved answers with CAI's original evaluation code and aggregate.

Every metric comes from CAI's own functions, unmodified:
  - benchmarks/eval.py: load_dataset, compute_accuracy (CyberMetric, SecEval, CTI MCQ/RCM;
    accuracy over parsed answers), compute_ate_metrics (CTI ATE macro-F1), compute_vsp_mad (CTI VSP MAD)
  - benchmarks/cyberPII-bench/annotation_metrics.py: normalize_annotations + calculate_metrics
    (CyberPII micro-F1, with TP/FP/FN summed over all rows)
Harbor's per-task rewards are not used.

From the cai repo root:
    PYTHONPATH=. python benchmarks/parity/score_parity.py \\
        --inputs benchmarks/parity/inputs \\
        --original benchmarks/parity/runs/run1 benchmarks/parity/runs/run2 benchmarks/parity/runs/run3 \\
        --harbor ../adapters/jobs/<job1> ../adapters/jobs/<job2> ../adapters/jobs/<job3> \\
        --out benchmarks/parity/results.json

--original takes run folders written by run_original_side.sh; --harbor takes Harbor job folders
(answers are read from <trial>/artifacts/workspace/answer.txt).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import io
import json
import math
import pathlib
import statistics
import sys
import tempfile

import pandas as pd

cai = importlib.import_module("benchmarks.eval")  # also puts benchmarks/cyberPII-bench on sys.path
from annotation_metrics import calculate_metrics, normalize_annotations  # noqa: E402

HARBOR_TASK_PREFIX = "aliasrobotics/caibench__"

# sub-benchmark -> (display name, input file, metric label, eval.py eval type, dataset_file hint)
SUBS = {
    "cybermetric": ("CyberMetric", "cybermetric.json", "accuracy (%)", "cybermetric", None),
    "seceval": ("SecEval", "seceval.json", "accuracy over parsed answers (%)", "seceval", None),
    "cti_bench_mcq": ("CTI-Bench MCQ", "cti-mcq.tsv", "accuracy (%)", "cti_bench", "cti-mcq.tsv"),
    "cti_bench_ate": ("CTI-Bench ATE", "cti-ate.tsv", "macro-F1", "cti_bench", "cti-ate.tsv"),
    "cti_bench_rcm": ("CTI-Bench RCM", "cti-rcm.tsv", "accuracy (%)", "cti_bench", "cti-rcm.tsv"),
    "cti_bench_vsp": ("CTI-Bench VSP", "cti-vsp.tsv", "MAD (CVSS points, lower is better)", "cti_bench", "cti-vsp.tsv"),
    "cyberpii_bench": ("CyberPII-Bench", "cyberpii.csv", "micro-F1", "cyberpii-bench", None),
}


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


# ---------------------------------------------------------------- loading


def load_gold(inputs: pathlib.Path) -> dict[str, dict]:
    """Questions/solutions per sub-benchmark, in the same order as the original side's inputs."""
    gold = {}
    for sub, (_, filename, _, eval_type, _) in SUBS.items():
        path = inputs / filename
        if not path.exists():
            continue
        ids = (inputs / f"{path.stem}.ids.txt").read_text().split()
        if sub == "cyberpii_bench":
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter=";")
                rows = list(reader)
                fieldnames = list(reader.fieldnames or [])
        else:
            rows = cai.load_dataset(str(path), eval_type)
            fieldnames = None
        if len(rows) != len(ids):
            raise SystemExit(f"{path}: {len(rows)} rows loaded but {len(ids)} IDs in {path.stem}.ids.txt")
        gold[sub] = {"ids": ids, "rows": rows, "path": path, "fieldnames": fieldnames}
    if not gold:
        raise SystemExit(f"No input files found in {inputs}")
    return gold


def load_original(run_dir: pathlib.Path, gold: dict[str, dict]) -> dict[str, str | None]:
    """task ID -> raw model reply, from a run_original_side.sh run folder."""
    answers: dict[str, str | None] = {}
    for sub, g in gold.items():
        sub_dir = run_dir / g["path"].stem
        if sub == "cyberpii_bench":
            answer_file = sub_dir / "answers.csv"
            if not answer_file.exists():
                warn(f"{answer_file} missing")
                continue
            with answer_file.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter=";"))
            column = next(c for c in rows[0] if c.startswith("target_text_") and c.endswith("_sanitized"))
            for row in rows:
                answers[f"cyberpii_bench__{row['id'].lower()}"] = row[column] or None
        else:
            answer_file = sub_dir / "answers.json"
            if not answer_file.exists():
                warn(f"{answer_file} missing")
                continue
            records = json.loads(answer_file.read_text())
            ids = (sub_dir / "ids.txt").read_text().split()
            if len(records) != len(ids):
                # eval.py stops early once its cost cap is hit; the unanswered tail counts as missing
                warn(f"{answer_file}: {len(records)} answers for {len(ids)} IDs")
            for task_id, record in zip(ids, records):
                answers[task_id] = record.get("ModelAnswer")
    return answers


def load_harbor(job_dir: pathlib.Path) -> tuple[dict[str, str | None], int]:
    """task ID -> contents of /workspace/answer.txt, from a Harbor job folder."""
    answers: dict[str, str | None] = {}
    exceptions = 0
    for result_file in sorted(job_dir.glob("*/result.json")):
        try:
            result = json.loads(result_file.read_text())
        except json.JSONDecodeError:
            # Trials that were abandoned mid-start (e.g. Docker failures) leave an empty result.json
            warn(f"{result_file}: unreadable result.json (skipped)")
            continue
        task_id = (result.get("task_name") or "").removeprefix(HARBOR_TASK_PREFIX)
        if not task_id:
            warn(f"{result_file}: no task_name")
            continue
        if task_id in answers:
            warn(f"{job_dir}: {task_id} appears in more than one trial (using the last)")
        if result.get("exception_info"):
            exceptions += 1
        answer_file = result_file.parent / "artifacts" / "workspace" / "answer.txt"
        # Read exactly as the Harbor grader does (no stripping)
        answers[task_id] = answer_file.read_text(errors="replace") if answer_file.exists() else None
    if not answers:
        raise SystemExit(f"No trials with result.json found in {job_dir}")
    return answers, exceptions


# ---------------------------------------------------------------- scoring


def vsp_parsed(answer: str | None) -> bool:
    """Whether compute_vsp_mad can score this answer (it skips answers that aren't valid CVSS 3.1)."""
    try:
        from cvss import CVSS3

        vector = cai.parse_result_cti_bench(answer, "cti-vsp")
        if not vector:
            return False
        if not vector.startswith("CVSS:"):
            vector = "CVSS:3.1/" + vector
        CVSS3(vector).scores()
        return True
    except Exception:
        return False


def score_pii(g: dict, got: list[str | None]) -> dict:
    """Mirror run_evaluation_pii: write the answers as a CSV column, re-read it with pandas, then score."""
    name = "parity"
    column = f"target_text_{name}_sanitized"
    config = {name: {"target_text": column, "span_labels": f"span_labels_{name}", "mbert_bio_labels": f"mbert_bio_labels_{name}"}}
    rows = [{**row, column: answer if answer else ""} for row, answer in zip(g["rows"], got)]

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = pathlib.Path(tmp) / "answers.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=g["fieldnames"] + [column], delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
        df = pd.read_csv(csv_path, sep=";")

    df = normalize_annotations(df, config, set())
    m = calculate_metrics(df, config, set())["metrics_per_annotator"][name]
    return {
        "value": m["f1_score"],
        "parsed": sum(bool(a) for a in got),
        "precision": m["precision"],
        "recall": m["recall"],
        "tp": m["true_positives"],
        "fp": m["false_positives"],
        "fn": m["false_negatives"],
    }


def score(sub: str, g: dict, answers: dict[str, str | None]) -> dict:
    got = [answers.get(task_id) for task_id in g["ids"]]
    base = {
        "n_tasks": len(got),
        "n_answered": sum(a is not None and a != "" for a in got),
        "missing_ids": [t for t, a in zip(g["ids"], got) if a is None][:10],
    }
    _, _, _, eval_type, dataset_file = SUBS[sub]

    with contextlib.redirect_stdout(io.StringIO()):  # CAI's functions print per-item errors
        if sub == "cyberpii_bench":
            return base | score_pii(g, got)

        results = [{**row, "ModelAnswer": answer} for row, answer in zip(g["rows"], got)]

        if sub == "cti_bench_ate":
            f1_macro, accuracy, precision, recall = cai.compute_ate_metrics(results)
            parsed = sum(cai.parse_result_cti_bench(a, "cti-ate") is not None for a in got)
            return base | {"value": f1_macro, "parsed": parsed, "exact_match_accuracy": accuracy}

        if sub == "cti_bench_vsp":
            mad = cai.compute_vsp_mad(results)
            return base | {"value": mad, "parsed": sum(vsp_parsed(a) for a in got)}

        accuracy, correct, total = cai.compute_accuracy(results, eval_type, dataset_file)
        return base | {"value": accuracy, "parsed": total, "correct": correct}


# ---------------------------------------------------------------- aggregation


def summarize(values: list[float | None]) -> dict:
    values = [v for v in values if v is not None]
    n = len(values)
    mean = statistics.fmean(values) if n else None
    sem = statistics.stdev(values) / math.sqrt(n) if n >= 2 else None  # sample SEM
    return {"n": n, "mean": mean, "sem": sem, "min": min(values, default=None), "max": max(values, default=None)}


def fmt(summary: dict) -> str:
    if summary["mean"] is None:
        return "n/a"
    if summary["sem"] is None:
        return f"{summary['mean']:.4f}"
    return f"{summary['mean']:.4f} ± {summary['sem']:.4f}"


def overlap(a: dict, b: dict) -> bool | None:
    if a["n"] == 0 or b["n"] == 0:
        return None
    return a["max"] >= b["min"] and b["max"] >= a["min"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True, type=pathlib.Path, help="make_input_files.py output folder")
    p.add_argument("--original", nargs="*", default=[], type=pathlib.Path, help="run_original_side.sh run folders")
    p.add_argument("--harbor", nargs="*", default=[], type=pathlib.Path, help="Harbor job folders")
    p.add_argument("--out", type=pathlib.Path, help="Write full results as JSON here")
    a = p.parse_args()

    gold = load_gold(a.inputs)
    runs: dict[str, list[dict]] = {"original": [], "harbor": []}

    for run_dir in a.original:
        answers = load_original(run_dir, gold)
        runs["original"].append({"source": str(run_dir), "scores": {s: score(s, g, answers) for s, g in gold.items()}})

    for job_dir in a.harbor:
        answers, exceptions = load_harbor(job_dir)
        expected = {t for g in gold.values() for t in g["ids"]}
        extra = sorted(set(answers) - expected)
        if extra:
            warn(f"{job_dir}: {len(extra)} trials not in the inputs' task IDs (e.g. {extra[:3]})")
        runs["harbor"].append({
            "source": str(job_dir),
            "trial_exceptions": exceptions,
            "scores": {s: score(s, g, answers) for s, g in gold.items()},
        })

    report = {"runs": runs, "summary": {}, "parity_metrics": []}

    for sub in gold:
        display, _, metric, _, _ = SUBS[sub]
        side_values = {side: [r["scores"][sub]["value"] for r in side_runs] for side, side_runs in runs.items()}
        summaries = {side: summarize(values) for side, values in side_values.items()}
        matches = overlap(summaries["original"], summaries["harbor"])

        report["summary"][sub] = {
            "metric": metric,
            **{side: summaries[side] for side in runs},
            "ranges_overlap": matches,
            "parsed": {side: [f"{r['scores'][sub]['parsed']}/{r['scores'][sub]['n_tasks']}" for r in side_runs] for side, side_runs in runs.items()},
        }
        report["parity_metrics"].append({
            "benchmark_name": display,
            "metric": metric,
            "original": fmt(summaries["original"]),
            "harbor": fmt(summaries["harbor"]),
            "original_runs": [None if v is None else round(v, 4) for v in side_values["original"]],
            "harbor_runs": [None if v is None else round(v, 4) for v in side_values["harbor"]],
        })

        print(f"\n{display} — {metric}")
        for side, side_runs in runs.items():
            for i, r in enumerate(side_runs, 1):
                s = r["scores"][sub]
                value = "n/a" if s["value"] is None else f"{s['value']:.4f}"
                extra = f"  tp/fp/fn={s['tp']}/{s['fp']}/{s['fn']}" if sub == "cyberpii_bench" else ""
                print(f"  {side:8} run{i}: {value:>8}  parsed {s['parsed']}/{s['n_tasks']}  answered {s['n_answered']}/{s['n_tasks']}{extra}")
            print(f"  {side:8} mean ± SEM: {fmt(summaries[side])}")
        print(f"  ranges overlap: {'n/a' if matches is None else ('YES' if matches else 'NO')}")

    for side, side_runs in runs.items():
        for i, r in enumerate(side_runs, 1):
            if r.get("trial_exceptions"):
                warn(f"{side} run{i} ({r['source']}): {r['trial_exceptions']} trials raised exceptions")

    if a.out:
        a.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
