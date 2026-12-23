# GRIT-Flow

Code for *Instruction-Driven Route Planning on Large-Scale Road Networks via
Agentic Workflow Optimization*. The layout follows
[AFlow](https://github.com/FoundationAgents/AFlow).

```text
run.py          optimization
evaluate.py     evaluation of a fixed workflow
split.py        validation and test split
config/         run settings
scripts/        optimizer, prompts, operators, execution runtime
benchmarks/     InstructOSM split, evaluator, metrics
baselines/      GTI and CodeGraph
data/           validation and test splits with checksums
workspace/InstructOSM/workflows/
  round_1/      initial workflow
  seed42/round_12/    final workflow, seed 42
  seed123/round_17/   final workflow, seed 123
  seed456/round_13/   final workflow, seed 456
```

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
```

Download [InstructOSM](https://huggingface.co/datasets/HBNU-NLP/InstructOSM)
into `data/InstructOSM`.

```bash
hf download HBNU-NLP/InstructOSM --repo-type dataset --local-dir data/InstructOSM
```

Set the API keys.

```bash
export GRIT_FLOW_OPTIMIZER_API_KEY=...
export GRIT_FLOW_EXECUTOR_API_KEY=...
```

## Run

These commands call paid APIs and execute generated Python. Run them in an
isolated environment.

Evaluate a final workflow on the test split. Use `seed123/round_17` or
`seed456/round_13` for the other seeds.

```bash
python evaluate.py --config config/paper_full.yaml \
  --workflow workspace/InstructOSM/workflows/seed42/round_12 --split test \
  --allow-full-split --acknowledge-generated-code-risk
```

Run the optimization. New rounds are written to `workspace/InstructOSM_run/`.

```bash
python run.py --config config/paper_full.yaml \
  --allow-large-run --acknowledge-generated-code-risk
```

Use `config/smoke.yaml` for a small trial run.

The GTI and CodeGraph baselines are in [baselines/](baselines/).

The splits in `data/` can be regenerated with the following command.

```bash
python split.py \
  --input data/InstructOSM/instructions/all_instruction_samples.jsonl \
  --output-dir runs/splits
```

## License

MIT for the code. InstructOSM, including the split files in `data/`, contains
information from OpenStreetMap, which is made available under the Open Database
License (ODbL).
