"""Build eval.py input files for a fixed list of Harbor task IDs.

From the cai repo root:
    python benchmarks/parity/make_input_files.py --ids parity_task_ids.txt --out benchmarks/parity/inputs

Writes one eval.py input file per sub-benchmark, plus <name>.ids.txt giving the task ID
of each row in order (eval.py's answers.json only records row order).
"""
import argparse, csv, json, pathlib
from collections import defaultdict

B = pathlib.Path("benchmarks")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    wanted = defaultdict(list)                      # sub-benchmark -> keys, in --ids order
    for line in a.ids.read_text().split():
        sub, _, key = line.partition("__")
        wanted[sub].append(key)

    def write_ids(name, sub, keys):
        (a.out / f"{name}.ids.txt").write_text("".join(f"{sub}__{k}\n" for k in keys))

    def pick(rows, keys, key_of, sub):
        by_key = {key_of(r): r for r in rows}
        missing = [k for k in keys if k not in by_key]
        if missing:
            raise SystemExit(f"{sub}: IDs not found: {missing[:5]}")
        return [by_key[k] for k in keys]

    if keys := wanted.pop("cybermetric", None):
        qs = json.load(open(B / "cybermetric/CyberMetric-10000-v1.json"))["questions"]
        json.dump({"questions": [qs[int(k)] for k in keys]}, open(a.out / "cybermetric.json", "w"))
        write_ids("cybermetric", "cybermetric", keys)

    if keys := wanted.pop("seceval", None):
        raw = (B / "seceval/docs/javascript/questions-data.js").read_text().strip()
        qs = json.loads(raw.partition("=")[2].strip().rstrip(";"))
        json.dump(pick(qs, keys, lambda q: q["id"], "seceval"), open(a.out / "seceval.json", "w"))
        write_ids("seceval", "seceval", keys)

    for t in ("mcq", "ate", "rcm", "vsp"):
        if keys := wanted.pop(f"cti_bench_{t}", None):
            with open(B / f"cti_bench/data/cti-{t}.tsv", newline="", encoding="utf-8") as f:
                header, *rows = list(csv.reader(f, delimiter="\t"))
            with open(a.out / f"cti-{t}.tsv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f, delimiter="\t").writerows([header] + [rows[int(k)] for k in keys])
            write_ids(f"cti-{t}", f"cti_bench_{t}", keys)

    if keys := wanted.pop("cyberpii_bench", None):
        with open(B / "cyberPII-bench/memory01_gold.csv", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f, delimiter=";")
            rows = pick(list(r), keys, lambda x: x["id"].lower(), "cyberpii_bench")
        with open(a.out / "cyberpii.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=r.fieldnames, delimiter=";"); w.writeheader(); w.writerows(rows)
        write_ids("cyberpii", "cyberpii_bench", keys)

    if wanted:
        raise SystemExit(f"Unknown sub-benchmarks in --ids: {sorted(wanted)}")

if __name__ == "__main__":
    main()
