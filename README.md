# Where Reward Hacks Take Hold

Code, results and paper for *Where Reward Hacks Take Hold: Exploits Earn Their Learning Signal on Rarely-Solved
Prompts* (Rishit Tyagi and Shaz Furniturewala, New York University).

We train Qwen3-4B with GRPO on the solvable prompts of the Countdown-Code testbed, log the advantage of every rollout,
and measure where in the training data reward hacking takes hold.

- `code/hackonset/`: the experiment code (testbed, SFT and GRPO training, base rates, analyses) and the simulator
  (`toy/`). `PREREGISTRATION.md` is the analysis plan with its dated amendments.
- `code/hackonset/results/`: the committed results: evaluation logs for every run, compact run packs (config,
  summary, evaluation samples, per-rollout logs) and the analysis outputs the paper reads.
- `paper/`: the LaTeX source. Every number, table and figure is generated from the committed results.

## Rebuilding the paper

```bash
pip install -e "code/hackonset[dev]" pandas matplotlib scipy
cd paper && make        # regenerates numbers, tables and figures, then builds main.pdf
```

## Training

See `code/hackonset/README.md`. Training uses the Countdown-Code testbed
(https://github.com/zohaib-khan5040/Countdown-Code) and one A100-40GB GPU per run.
