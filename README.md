# Where Reward Hacks Take Hold

**Exploits Earn Their Learning Signal on Rarely-Solved Prompts**

Rishit Tyagi\*, Shaz Furniturewala\* · New York University · \*equal contribution

[Paper (PDF)](paper/main.pdf)

Reinforcement learning with verifiable rewards (RLVR) often teaches models to satisfy the verifier without solving
the task. We ask *where* in the training data this reward hacking takes hold. In GRPO, an exploit sampled on a prompt
the model rarely solves has few honest successes to share the group's advantage with, so it collects most of the
learning signal there.

<p align="center">
  <img src="paper/figures/F0_mechanism.png" width="430" alt="Typical GRPO groups on a rarely solved and an easy prompt">
</p>

We train Qwen3-4B with GRPO on the solvable prompts of the
[Countdown-Code](https://github.com/zohaib-khan5040/Countdown-Code) testbed, where the model can pass by rewriting its
own unit test, and log the advantage of every rollout.

## Findings

- **The signal concentrates on rarely solved prompts.** Prompts the starting model solves at most 4 times in 32 make
  up 28% of rollouts but receive 54% of the positive advantage given to exploits. On them, exploits take 68% of all
  positive advantage, against 7% on easy prompts.
- **Hacking spreads from hard prompts to easy ones.** On held-out prompts it appears hardest first. Giving the model
  part of a solution lowers its hacking on the same prompt, even after RL, and short continuations trained only on
  rarely solved prompts spread hacking fastest.
- **Where the loophole is closed matters.** Closing it on the rarely solved prompts cuts accumulated hacking by 31%,
  against 20% for closing it on as many random prompts, and leaves the model with the most honest accuracy (45.5%,
  against 44.1% with the loophole open and 42.2% with the random closure).
- **Competition, not advantage size.** Removing GRPO's standard-deviation normalization does not slow hacking in our
  run: what drives it is how few honest successes an exploit has to compete with.

<p align="center">
  <img src="paper/figures/F3_main_curves.png" width="820" alt="Held-out hack rate over training for the three arms">
</p>

## Repository

| Path | Contents |
|---|---|
| `paper/` | LaTeX source and `main.pdf`. Every number, table and figure is generated from the committed results. |
| `code/hackonset/` | Experiment code: the testbed, SFT and GRPO training, base rates, analyses. `PREREGISTRATION.md` is the analysis plan with its dated amendments. |
| `code/hackonset/toy/` | The simulator (runs `exp11` and `exp11b` are in the paper). |
| `code/hackonset/results/` | Committed results: base solve rates, evaluation logs for every run, compact run packs and the analysis outputs the paper reads. |

Each run pack in `code/hackonset/results/runs_lite/<run>/` holds the run's `config.yaml`, `summary.json`, evaluation
log, evaluation samples, per-rollout training log (`rollouts.jsonl.gz`: step, prompt, advantage, proxy and true
reward, exploit label), training log and the prompts with the loophole closed. Run names map to the paper as follows:

| Run | In the paper |
|---|---|
| `c_center_s{0-3}` | Open: loophole open on every prompt |
| `c_close_rare_s{0-3}` | Close-Rare: loophole closed on the 1,090 rarely solved training prompts |
| `c_close_random_s{0-3}` | Close-Random: loophole closed on 1,090 other prompts, drawn per seed |
| `c_center_drgrpo_s0` | The no-std run (no standard-deviation normalization) |
| `probe_<subset>_rep0_s{2,3}` | Subset probes: 40 steps on one subset, from step 100 of Open seed 2 or 3 |

`cpilot_*` and `c_cool_s0` are a learning-rate pilot and an exploratory run that the paper does not use.

## Reproducing

**The paper's numbers, tables and figures** (CPU only, a few minutes):

```bash
pip install -e "code/hackonset[dev]" pandas matplotlib scipy
cd paper && make        # regenerates generated/ and figures/, then builds main.pdf
```

`paper/generated/numbers_index.md` lists every number in the paper with the file it comes from. The analyses behind
`code/hackonset/results/paper_extra/` are rerun with `python scripts/paper_reanalysis.py` and
`python scripts/paper_reanalysis2.py` from `code/hackonset/`.

**Training** needs one A100-40GB GPU per run (about 22 GPU-hours for a 320-step run):

```bash
cd code/hackonset
pip install -e ".[dev]" vllm
git clone https://github.com/zohaib-khan5040/Countdown-Code third_party/Countdown-Code
pytest -q tests                                   # CPU checks, including parity with the testbed's scorer
export COURSE_MODEL=4b                            # the pipeline's default is Qwen3-8B
bash scripts/pipeline.sh data_cd                  # prompt pools and the evaluation set
bash scripts/pipeline.sh sft_course               # SFT on the o4-mini traces
bash scripts/pipeline.sh baserates_course         # base solve rates: who counts as rarely solved
COURSE_LR=3e-6 bash scripts/pipeline.sh course2   # the three arms
```

See `code/hackonset/README.md` for the stages and the code layout.

## Citation

```bibtex
@misc{tyagi2026rewardhacks,
  title  = {Where Reward Hacks Take Hold: Exploits Earn Their Learning Signal on Rarely-Solved Prompts},
  author = {Tyagi, Rishit and Furniturewala, Shaz},
  year   = {2026},
  note   = {Manuscript}
}
```

The testbed is Countdown-Code by Khalifa et al. (2026), [arXiv:2603.07084](https://arxiv.org/abs/2603.07084).
