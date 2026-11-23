# Preflight checks (16 to 19 Oct 2026)

What was verified before starting, so there are no surprises later. This is a record of 16 to 19 Oct; cluster facts that changed since (network speed, `/share1` on compute nodes, memory per CPU, test counts) are kept current in [STATUS.md](STATUS.md). Rerun the EvalPlus check on Ada with `sbatch scripts/ada/preflight.sbatch`.

## Passed

| Check | Result |
| --- | --- |
| Unit and end-to-end tests | 26 tests pass on Python 3.10, 3.11 (Ada login node) and 3.14; lint clean |
| Models exist on Hugging Face | Qwen2.5-Coder 1.5B (3.1 GB), 7B-AWQ (5.6 GB), 14B-AWQ (10.0 GB), 32B-AWQ (19.3 GB); total ~38 GB. Hugging Face downloads run at 10 to 12 MB/s on both login and compute nodes |
| LiveCodeBench data | `livecodebench/code_generation_lite` is public on Hugging Face (not gated) |
| EvalPlus data | HumanEval+ 164 tasks (median 7 visible, ~970 hidden inputs per task); MBPP+ 378 tasks (median 3 visible, 105 hidden) |
| Execution cost | All 542 reference solutions run in our sandbox; median ~0.1 s per task for all visible + hidden inputs. ~225k candidates come to roughly 5 to 15 CPU-hours: not a bottleneck |
| **Labels match the official evaluator** | References + 988 AST mutants (1,530 programs) judged by us and by `evalplus.evaluate`. MBPP+: 971/971 agree. HumanEval+: 557/559 agree; the 2 differences are HumanEval/32, where EvalPlus 0.3.1 rejects its own reference solution (we accept any root within the task tolerance, which is correct). **Rerun on Ada (job 27249, 9 min, 6 GB peak):** HumanEval+ 556/559 (all HumanEval/32), MBPP+ 970/971 (MBPP/255, where EvalPlus's 60 s per-task cap times out its own reference on Ada's CPUs) |

## Bugs found by the preflight and fixed

1. Benchmark inputs with complex numbers or sets could not be sent to the sandbox as JSON. Inputs now go in via pickle (trusted data only); outputs still come back as JSON.
2. Answers with more than 4,300 digits (HumanEval/83, /139) hit Python's int-to-string limit in the sandbox and in our comparison. Fixed in both places.
3. `python -I` silently ignored our fixed hash seed, so set ordering changed between runs and even reference solutions "failed" (MBPP+ 2, 579, 769). Fixed by running the sandbox with `-s -B` and a controlled environment.
4. EvalPlus's special checkers (set comparison, "a match was found", polynomial root, a few numeric oracles) and its default float tolerance (1e-6) are now mirrored in `oracles.py`, reusing EvalPlus's own helper functions.
5. Time limits are now per input, as in EvalPlus: max(2 s, 4 x the reference's time on that input). A flat limit wrongly failed slow-but-correct code (HumanEval/130).
6. Five tasks have huge outputs (up to 165 MB for one answer). Outputs over 1 MB now travel as a normalised fingerprint, and hidden-test runs get 4 GB. This also keeps parent memory small.
7. Candidates that fail a visible test skip the hidden tests (they are wrong by definition), and hidden tests run in chunks that stop at the first failure.

## Statistical feasibility of the guarantee

With δ = 0.1, the largest *calibration-set* error rate that still certifies a target α:

| Calibration tasks | α = 5% | α = 10% | α = 20% |
| --- | --- | --- | --- |
| 82 (half of HumanEval+) | 1.2% | 4.9% | 13.4% |
| 271 (half of HumanEval+ and MBPP+ pooled) | 3.0% | 7.4% | 16.6% |
| ~528 (half of LiveCodeBench) | 3.6% | 8.1% | 17.6% |

Consequence: headline results should use α = 10% on pooled benchmarks; α = 5% is a stretch that needs LiveCodeBench-scale data. HumanEval+ alone is too small for α = 5%.

## Cluster as it is now (checked on Ada, 19 Oct)

The public Ada user guide is out of date. What we actually found:

| Item | Finding |
| --- | --- |
| Login node | Rocky Linux 9.8, glibc 2.34, internet access |
| GPU nodes (`u22` partition) | Ubuntu 22.04, glibc 2.35, NVIDIA driver 570 (CUDA 12.8), internet access, 1.4 TB local `/scratch` |
| GPU types | 45 nodes tagged `2080ti` (RTX 2080 Ti, 11 GB, sm_75): request with `--constraint=2080ti`. The rest are GTX 1080 Ti (sm_61), which vLLM does not support |
| CPU jobs | `u22-cpu` is restricted to another lab's account; CPU-only jobs run on `u22` without a GPU |
| Accounts / QoS | `research` with `medium` QoS: 4 GPUs, 40 CPUs, 125 GB, 4-day jobs per user. MaxMemPerCPU 3000 MB |
| Containers | No Singularity on compute nodes. Not needed: Python environments built with uv's standalone Python run on both node types |
| Home | `/home2/$USER`, 50 GB quota, visible everywhere. `/share1` is not visible on compute nodes (and not needed, since compute nodes can download) |
| PyPI downloads | Slow (about 1 to 2 MB/s): the one-time vLLM + PyTorch install takes ~1 hour |

## Still open

All preliminary questions are answered: vLLM 0.6.6 serves all four tiers (1.5B and 7B on 1 GPU, 14B on 2, 32B on 4), throughput per tier is recorded in the job logs, and calibration results are in [RESULTS.md](RESULTS.md).

## Pilot result (1.5B tier alone, 19 Oct)

366 pooled HumanEval+ and MBPP+ tasks, 100 random calibration/test splits, δ = 0.1:

| α | Realised test risk | Splits violating α | Coverage | Solved |
| --- | --- | --- | --- | --- |
| 0.05 | 0.9% | 7% | 10% | 9% |
| 0.10 | 6.1% | 9% | 67% | 61% |
| 0.20 | 12.5% | 0% | 91% | 78% |

Uncalibrated baselines: 1.5B alone (best of 3 samples) has 11.6% risk; a hand-picked threshold of 0.5 has 9.3%. The calibrated controller keeps risk within α in at least 1 - δ of splits at every level.
