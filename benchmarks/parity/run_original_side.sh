#!/usr/bin/env bash
# Run one original-side parity run: CAI's unmodified benchmarks/eval.py on every input file
# written by make_input_files.py, then copy each sub-benchmark's saved answers into
# benchmarks/parity/runs/<run_name>/<name>/ so score_parity.py can read them.
#
# Usage (any directory; venv active; ANTHROPIC_API_KEY exported):
#   bash benchmarks/parity/run_original_side.sh <run_name> [inputs_dir] [model] [backend]
#   bash benchmarks/parity/run_original_side.sh run1
#   bash benchmarks/parity/run_original_side.sh pilot benchmarks/parity/pilot-inputs
#
# Defaults: inputs_dir=benchmarks/parity/inputs, model=claude-haiku-5-5, backend=anthropic

set -euo pipefail

RUN=${1:?usage: run_original_side.sh <run_name> [inputs_dir] [model] [backend]}
IN=${2:-benchmarks/parity/inputs}
MODEL=${3:-claude-haiku-5-5}
BACKEND=${4:-anthropic}

# eval.py writes outputs relative to the working directory, so run from the repo root
cd "$(dirname "$0")/../.."
export PYTHONPATH=.

DEST="benchmarks/parity/runs/$RUN"
if [ -e "$DEST" ]; then
    echo "error: $DEST already exists (pick a new run name)" >&2
    exit 1
fi
[ -d "$IN" ] || { echo "error: inputs dir $IN not found (run make_input_files.py first)" >&2; exit 1; }
mkdir -p "$DEST"

# eval.py's model-name sanitisation, used in its output paths
SAFE=$(python -c "import sys; print(''.join(c if c.isalnum() or c in '-_' else '_' for c in sys.argv[1]))" "$MODEL")

{
    echo "run: $RUN"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "model: $MODEL"
    echo "backend: $BACKEND"
    echo "inputs: $IN"
    echo "cai commit: $(git rev-parse HEAD)"
    echo "submodules:"; git submodule status | sed 's/^/  /'
    echo "python: $(python --version 2>&1)"
    echo "litellm: $(python -c 'import importlib.metadata as m; print(m.version("litellm"))')"
} > "$DEST/meta.txt"

newest_output() {  # newest eval.py run dir for an eval type, or empty
    ls -1d "benchmarks/outputs/$1/${SAFE}_"* 2>/dev/null | sort | tail -1 || true
}

run_eval() {  # <name> <eval type> <input file>
    local name=$1 ev=$2 file=$3
    if [ ! -f "$file" ]; then
        echo "skip $name ($file not found)"
        return
    fi
    echo "=== $name"
    local before after
    before=$(newest_output "$ev")
    python benchmarks/eval.py -B "$BACKEND" -m "$MODEL" -e "$ev" -d "$file" > "$DEST/$name.log" 2>&1
    after=$(newest_output "$ev")
    if [ -z "$after" ] || [ "$after" = "$before" ] || [ ! -f "$after/answers.json" ]; then
        echo "error: no new eval.py output for $name (see $DEST/$name.log)" >&2
        exit 1
    fi
    mkdir -p "$DEST/$name"
    cp "$after/answers.json" "$after/information.txt" "$DEST/$name/"
    cp "${file%.*}.ids.txt" "$DEST/$name/ids.txt"
    echo "$after" > "$DEST/$name/source.txt"
    tail -n 2 "$DEST/$name.log"
}

run_eval cybermetric cybermetric "$IN/cybermetric.json"
run_eval seceval seceval "$IN/seceval.json"
for t in mcq ate rcm vsp; do
    run_eval "cti-$t" cti_bench "$IN/cti-$t.tsv"
done

# CyberPII writes next to its input file (not benchmarks/outputs) and overwrites the CSV each run
if [ -f "$IN/cyberpii.csv" ]; then
    echo "=== cyberpii"
    python benchmarks/eval.py -B "$BACKEND" -m "$MODEL" -e cyberpii-bench -d "$IN/cyberpii.csv" > "$DEST/cyberpii.log" 2>&1
    mkdir -p "$DEST/cyberpii"
    cp "$IN/cyberpii_${SAFE}.csv" "$DEST/cyberpii/answers.csv"
    cp "$IN/cyberpii.ids.txt" "$DEST/cyberpii/ids.txt"
    metrics_dir=$(ls -1td "$IN/$SAFE"/output_metrics_* | head -1)
    cp -R "$metrics_dir" "$DEST/cyberpii/metrics"
    grep -A4 "Overall Performance" "$DEST/cyberpii.log" || true
else
    echo "skip cyberpii ($IN/cyberpii.csv not found)"
fi

echo "done: $DEST"
