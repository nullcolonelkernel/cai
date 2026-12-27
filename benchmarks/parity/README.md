# CAIBench Parity (Original Side)

Original-side scripts for the [Harbor `caibench` adapter](https://github.com/harbor-framework/adapters/tree/main/src/caibench) parity experiments. Results: [harborframework/parity-experiments#409](https://huggingface.co/datasets/harborframework/parity-experiments/discussions/409).

## Reproduction Steps

1. Clone CAI and export API keys:
```bash
git clone --recurse-submodules https://github.com/nullcolonelkernel/cai.git
cd cai
uv sync --extra data --no-dev && source .venv/bin/activate

export ANTHROPIC_API_KEY=... OPENAI_API_KEY=...
```

2. Make parity inputs:
```bash
python benchmarks/parity/make_input_files.py \
  --ids benchmarks/parity/parity_task_ids.txt \
  --out benchmarks/parity/inputs
```

3. Run original side:
```bash
bash benchmarks/parity/run_original_side.sh run1 \
  benchmarks/parity/inputs claude-haiku-5-5 anthropic

bash benchmarks/parity/run_original_side.sh luna-run1 \
  benchmarks/parity/inputs gpt-6-luna openai
```

4. Score:
```bash
PYTHONPATH=. python benchmarks/parity/score_parity.py \
  --inputs benchmarks/parity/inputs \
  --original <original run dirs...> \
  --harbor <harbor job dirs...> \
  --out results.json
```

## Notes

- The CTI-Bench submodule commit pinned by CAI (`xashru/cti-bench@c527ae7`) no longer exists, so the fork pins `maveryn/cti-bench@4543e5b`.
- `inputs/`, `runs/` and result JSONs are generated locally and not committed.
