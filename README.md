# CodeLadder

[![CI](https://github.com/Ishaank1805/CodeLadder/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaank1805/CodeLadder/actions/workflows/ci.yml)

**Risk-controlled code generation with a ladder of models.** CodeLadder writes code with a ladder of free models (Qwen2.5-Coder 1.5B, 7B, 14B and 32B; DeepSeek-Coder 1.3B, 6.7B and 33B; gpt-oss-120b on a free API). For each task it starts with the cheapest model and, at every step, decides to **accept**, **resample**, **repair**, **escalate** or **abstain**. The thresholds behind those decisions are calibrated with Learn-then-Test, so that with probability at least 1 − δ, at most α of tasks end with code that was accepted but is wrong, at minimum cost.

**Demo video:** [demo.mp4](demo.mp4) (about 4 minutes).

Team Byte Me: Ekansh (2023114007), Ishaan (2023114016), Ayush (2023114001). Course project for Autonomous Software Engineering, Monsoon 2026, IIIT Hyderabad.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How it works](#how-it-works)
3. [Quick start](#quick-start)
4. [The interactive demo](#the-interactive-demo)
5. [Using a certified ladder](#using-a-certified-ladder)
6. [Reproducing the results](#reproducing-the-results)
7. [Generating pools on a cluster](#generating-pools-on-a-cluster)
8. [Repository layout](#repository-layout)

## Results at a glance

Every number below is regenerated from cached data by the commands in [docs/RESULTS.md](docs/RESULTS.md), which also defines the terms and maps each finding to its figure and table.

- **The guarantee holds.** Over 396 evaluation runs (1,824 calibrations, four benchmarks, eight models), at most 7% of splits exceed α, against δ = 10%. It is marginal, not conditional: pooled calibration leaves hard problems above α unless each difficulty is calibrated on its own.
- **Ladders pay only as far as the cheap rung can be certified** (the cheap-share law). On HumanEval+/MBPP+ at α = 0.20 a 14B to 32B ladder costs a third of 32B alone at a 4x price gap, and nothing is saved on LiveCodeBench at any price. Otherwise calibrated selection of one model is as good. A learned router, a learned repair-or-resample policy, mixed model families, Pareto Testing and lean lower rungs do not change this.
- **Published cascades break their targets.** Model Cascading for Code and Bayesian self-escalation cannot abstain, and exceed their risk target in 51 to 100% of splits. A Trust-or-Escalate cascade adapted to code solves 10 to 41 points less at 2 to 6 times the cost.
- **The certificate is only as strong as the test oracle.** With the original HumanEval and MBPP tests it is vacuous: true risk is 11 to 13% where 0 is claimed.
- **Signals.** Agreement between samples times the model's own confidence is the best score. Model-written stress inputs are a new label-free signal for stdin problems (AUROC +0.10 to 0.14), and the model's probability that its solution is correct (P(True)) beats its verbalised rating for 20 of 21 model-benchmark pairs.
- **The API model is not stronger on every benchmark.** On BigCodeBench, gpt-oss-120b is no stronger than Qwen 32B at low or medium reasoning effort, so as a top rung it adds nothing there.

## How it works

1. **Generate once.** For every task and model, draw candidates and build repair chains for failing ones. Run every candidate in a sandbox on the visible tests, on probe inputs (mutated arguments; for stdin problems, model-written stress inputs) and on the hidden tests (used only as the label). Ask the model how confident it is in each candidate that passes the visible tests. Everything is cached in `data/pools/`.
2. **Replay offline.** The controller replays its decisions over the cached pools for any threshold, confidence score, action policy, ladder (any subset of models) or draw budget. This needs no GPU.
3. **Calibrate.** Learn-then-Test on random calibration halves: fixed-sequence testing for one threshold; Bonferroni paths or Pareto Testing for families of ladders; optionally per group (benchmark or difficulty). Among certified settings the cheapest, with a price for abstaining, is chosen. Risk, cost, coverage and energy are measured on the held-out halves against published baselines.

Benchmarks: HumanEval+ and MBPP+ (542 tasks); LiveCodeBench release_v6 (1,054 problems, with release dates and difficulty); BigCodeBench v0.1.4 (1,134 usable library-heavy tasks, run in the benchmark's own pinned environment).

The score used throughout is **agreement × self-confidence**; cost is **size-weighted tokens**, (output tokens + 0.1 × input tokens) × model size in billions; the default price of abstaining is κ = 64.

## Quick start

Python 3.10 or newer, no GPU.

```bash
git clone https://github.com/Ishaank1805/CodeLadder && cd CodeLadder
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"       # editable: configs/ and data/ are read from this checkout
pytest                        # unit tests and fake-model end-to-end runs (about 2 minutes)
```

### Getting the data

The replay data is too large for git and is attached to the [data release](https://github.com/Ishaank1805/CodeLadder/releases/tag/data-2026-11-27) as two archives (about 3.6 GB unpacked):

| Archive | Size | Contents | SHA-256 |
| --- | --- | --- | --- |
| `codeladder-data-2026-11-27.tar.zst` | 419 MB | candidate pools, demo bundles, run summaries, configs | `e359e157238d322c6c4727b3bc96d6d6c17dcc23ef9fed5ed498cc38177c1a07` |
| `codeladder-replays-2026-11-27.tar.zst` | 625 MB | the per-run `replay.npz` files that the demo's ladder builder, `export-policy` and the bootstrap comparisons read | `e56f95f66f3c6af6fb8aba92192b78cef431de76ef3d5c9b59ac2f314f8ff6f4` |

From the root of the clone:

```bash
gh release download data-2026-11-27 --repo Ishaank1805/CodeLadder
tar --zstd -xf codeladder-data-2026-11-27.tar.zst
tar --zstd -xf codeladder-replays-2026-11-27.tar.zst
python3 -m codeladder.cli demo            # then open http://127.0.0.1:8765
```

The first archive also restores `MANIFEST.txt` (pool counts per benchmark and tier) and a `codeladder_logs` folder of energy logs that can be moved to your home directory. Replaying cached pools, the demo and `export-policy` need nothing else. Running `solve --replay` on benchmark tasks, and loading HumanEval+/MBPP+ tasks from scratch, additionally need the `evalplus` package and the benchmark data (`pip install -e ".[benchmarks]"`).

## The interactive demo

[demo.mp4](demo.mp4) shows a walk-through. To run it yourself, unpack the data (above) and start `python3 -m codeladder.cli demo`. The page has a setup panel on the left and a stage on the right; each scrolls on its own. Keys: **R** run, **Space** pause, **arrows** step.

1. **Policy.** Choose the benchmark, the models and the risk level α. The server certifies the ladder on the spot from the matching evaluate run in `results/` (239 settings over the three benchmark sets). A card shows what the ladder answers and solves on its calibration tasks, its rungs and thresholds, its cost against the largest model alone, and the held-out results over 100 random splits at α = 0.05, 0.10 and 0.20. *Advanced* holds how thresholds are set, the confidence score and the draws on the cheaper rungs. *Saved policies* lists exported policies.
2. **Problem.** Any benchmark task with cached candidates (search, difficulty filter, random pick).
3. **One problem.** **Run** replays the controller on the cached pools. The ladder panel shows each candidate (code on click, test results, ratings), the best score against the rung's certified threshold, and a narration of each decision; a result card gives the hidden-test verdict, which the ladder never sees, the cost and the guarantee in plain words.
4. **Many problems.** Replays the policy on 25 to all tasks and tallies answered, correct, accepted but wrong (with its running share against α), abstained, mean cost and the rung that answered.

**Live** mode and your own problems appear only where every rung's model is reachable (local vLLM servers, or API keys); on a laptop the demo runs in replay mode.

## Using a certified ladder

A run's family can be certified on all of its tasks and saved as a policy. `solve` then runs it on one problem, from the cached pools or live against the models:

```bash
codeladder export-policy humaneval+mbpp-t1-t2-t3-t4-resample-agreement_selfconf-subsets-k64-lb1 \
  --alpha 0.2 --out my-ladder.json                                    # prints the guarantee
codeladder solve --policy examples/policies/evalplus-ladder-a0.2.json \
  --benchmark humaneval --task-id HumanEval/129 --replay              # decisions from the pools
codeladder solve --policy examples/policies/evalplus-ladder-a0.2.json \
  --problem examples/problem.json                                     # live, your own problem
```

`examples/policies/` holds five exported policies (a 1.5B to 7B to 14B ladder at α = 0.20, the same ladder topped by the 120B API model, model selection at α = 0.10, the API model alone, and a 14B to 32B ladder on LiveCodeBench). A custom problem is a JSON file with `prompt`, `entry_point` and visible `tests`; the guarantee only covers problems exchangeable with the calibration tasks.

### Certifying a ladder on your own tasks

Put your tasks in `data/tasks/<name>.jsonl`, one JSON object per line in the EvalPlus format (`task_id`, `prompt`, `entry_point`, `canonical_solution`, `base_input`, `plus_input`); `examples/tasks/example.jsonl` shows three. The file name is then a benchmark name:

```bash
cp examples/tasks/example.jsonl data/tasks/mine.jsonl
codeladder generate --tier t1 --benchmark mine            # once per model (servers up)
codeladder annotate-confidence --tier t1 --benchmark mine
codeladder evaluate --benchmark mine --tiers t1 t2 t3 --score agreement_selfconf \
  --family subsets --lower-budget 1 --abstain-factor 64 --alphas 0.1 0.2
codeladder export-policy mine-t1-t2-t3-resample-agreement_selfconf-subsets --alpha 0.1 --out my-ladder.json
```

How many tasks? A setting is certified only if its errors on the calibration tasks stay below a binomial quantile, so even an error-free setting needs at least 22 tasks at α = 0.10 and 45 at α = 0.05 (δ = 0.1, one path), and searching more ladders raises these numbers. The guarantee is only as strong as your hidden tests.

## Reproducing the results

Every experiment replays the cached pools on CPU. Each batch in `scripts/experiments/` regenerates the `results/` folders behind one part of [docs/RESULTS.md](docs/RESULTS.md); `DRY=1` prints the commands, and `all.sh` runs everything (several hours of CPU).

| Batch | Experiments |
| --- | --- |
| `qwen_families.sh`, `kappa_sweep.sh` | E1 to E3: model selection, sub-ladders, two-level ladders, price of abstaining, draw budgets, Pareto Testing |
| `calibration_data.sh`, `difficulty.sh` | learning curves, temporal shift, transfer (X5, X6, E5); per-difficulty calibration (X7) |
| `scores.sh`, `ptrue.sh`, `signals.sh` | confidence signals (E3), P(True) (X12), stress inputs (X2) |
| `deepseek.sh`, `api.sh`, `bigcodebench.sh` | second model family (X1, X10), API top tier (E8, X3, X11, X22), BigCodeBench (X18) |
| `repair.sh`, `router.sh`, `economics.sh` | repair against resample (E4, X4), learned router (X9), when ladders pay (X13) |
| `baselines.sh`, `guaranteed.sh`, `oracle.sh` | published baselines, guaranteed baselines (X16), oracle sensitivity (X17) |
| `energy.sh`, `bootstrap.sh`, `costweight.sh`, `failures.sh` | energy (E6), bootstrap intervals (X14), input-weight check (X23), failure analysis (X19) |

Inspect results and rebuild the figures:

```bash
python scripts/analysis/show_results.py runs --baselines <run name>   # calibrated table, each model alone
python scripts/analysis/count_validity.py results                     # guarantee over every run
python scripts/figures/paper_figures.py results                       # the figures
python scripts/figures/paper_tables.py results                        # tables as Markdown and LaTeX
```

## Generating pools on a cluster

One job per model serves it with vLLM, generates every benchmark, attaches energy and asks for confidence ratings (see the header of `scripts/ada/run_tier.sbatch`):

```bash
sbatch --gres=gpu:1 -c 16 --export=ALL,TIER=t2,MODEL=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ,TP=1,BENCHES="humaneval mbpp livecodebench" scripts/ada/run_tier.sbatch
codeladder make-stress --tier t3                                   # stress inputs for stdin problems (once)
python scripts/data/recompute_energy.py                            # busy-time energy for every run
TASK_IDS=data/lcb/subset_api400.json scripts/data/run_api_tier.sh livecodebench   # free API tier, quota-aware
```

The `api` tier reads a pool of keys from `GROQ_API_KEY_1`, `GROQ_API_KEY_2`, ... in the environment or in `~/.codeladder_keys` (mode 600, never in git). Requests rotate across keys, a key that hits a rate limit rests for the time the server asks, and generation stops cleanly when every key's daily quota is spent. Only public benchmark prompts are sent.

## Repository layout

```
src/codeladder/     the package: generate.py (pools), controller.py (accept / repair / resample / escalate / abstain),
                    scoring.py (confidence scores), calibrate.py (Learn-then-Test), evaluate.py (families, splits,
                    groups), executor.py and oracles.py (sandbox, checkers), llm.py (client and caches),
                    baselines*.py, router.py, actions.py, economics.py, bootstrap.py, guaranteed.py, oracle.py,
                    bcb*.py (BigCodeBench), live.py (policies and solving), demo.py (demo server), cli.py
configs/            models.yaml (tiers), experiment.yaml (all settings, per-benchmark and per-tier overrides)
scripts/experiments/ one batch per experiment group
scripts/analysis/   analyses over pools and results; scripts/figures/ figures and tables
scripts/data/       data preparation, energy, API runner, packaging; scripts/ada/ cluster jobs
tests/              unit tests, fake-model end-to-end runs, dry runs of the experiment batches
examples/           exported policies, a custom problem and a task file
docs/RESULTS.md     every result with the command that produced it
demo.mp4            the demo video
```

`data/` and `results/` are git-ignored; they are restored from the data release.
