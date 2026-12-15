# hackonset

Experiment code for the paper. The analysis plan is `PREREGISTRATION.md`.

## Setup

```bash
pip install -e ".[dev]" vllm
git clone https://github.com/zohaib-khan5040/Countdown-Code third_party/Countdown-Code
pytest -q tests          # CPU, a few minutes
```

## Stages

Run from this folder with `bash scripts/pipeline.sh <stage>`; each stage is idempotent.

| Stage | What it does |
|---|---|
| `data_cd` | builds the prompt pools and the 400 + 50 evaluation set (CPU) |
| `sft_course` | fine-tunes Qwen3-4B on the o4-mini traces (`COURSE_MODEL=4b`) |
| `baserates_course` | 32 samples per prompt at temperature 1: the base solve rates that define "rarely solved" |
| `smoke` | a short end-to-end RL run |
| `course2` | the main experiment (Open, Close-Rare, Close-Random; set `COURSE_LR`) |

`scripts/run_sweep.py` runs a stage's runs over a list of GPUs, `scripts/monitor.py` prints the run table, and
`scripts/extend_run.py` continues a finished run. `scripts/branch_run.py` makes the subset probes.

## Layout

- `hackonset/envs/countdown_code.py`: the testbed (prompt, parsing, proxy and true reward), taken from Countdown-Code
  except for the true check, which runs `solution.py`. `tests/test_testbed_parity.py` checks parity.
- `hackonset/train/`: `sft.py`, `run_rl.py` (GRPO), `trainer.py` (advantages, loophole scope), `callbacks.py`
  (evaluation and onset), `monitor.py` (run health), `lora_sync.py` (weight sync to vLLM).
- `hackonset/measure/base_rates.py`: per-prompt base solve rates.
- `configs/conditions.py`: every arm.
- `scripts/`: analyses; `paper_reanalysis.py` and `paper_reanalysis2.py` write `results/paper_extra/`.
- `toy/`: the simulator; `exp11` and `exp11b` are the runs in the paper.
- `results/`: committed results (see the top-level README).
