# Numbers used in the reports and their sources

Runs are found by name under `results/` (`codeladder.results.find_result`); `python scripts/analysis/show_results.py runs <name>` prints them.

## Setup (configs/experiment.yaml, configs/models.yaml)
- 542 tasks: HumanEval+ 164, MBPP+ 378 (`data/pools/{humaneval,mbpp}/t1`).
- Models: Qwen2.5-Coder 1.5B (fp16), 7B, 14B, 32B (AWQ); vLLM 0.6.6 on RTX 2080 Ti (1, 1, 2, 4 GPUs).
- Generation: 20 samples per task and model, temperature 0.8, top-p 0.95, 1,024 output tokens; repair chains from 20 parents, up to 3 rounds; 20 probe inputs per task (type-aware mutations of the visible inputs).
- 64,282 candidates for the four Qwen models on HumanEval+/MBPP+ (counted 31 Oct over `data/pools`).
- Controller: 3 draws before the first acceptance check, at most 8 draws per rung, resample; 5 shuffled sample orders per task.
- Calibration: 100 random calibration/test halves, delta = 0.1, alpha in {0.05, 0.10, 0.20}, threshold grid step 0.05 (0.1 for ladders), exact binomial p-values, fixed-sequence testing per path, Bonferroni over paths; price of abstaining kappa = 64; lean ladders: one draw per lower rung.
- Cost: (output tokens + 0.1 x input tokens) x billions of parameters (`evaluate.make_cost_fn`, weighted_tokens).

## Pools (scripts/analysis/report_pools.py summarise, 31 Oct)
- Silent failures (visible tests pass, hidden fail) among visible-passing samples: 1.5B 12.2%, 7B 12.1%, 14B 11.2%, 32B 11.1%; HumanEval+ 3.9 to 8.6%, MBPP+ 13.6 to 14.9%.
- pass@1: 57.7%, 73.6%, 77.8%, 79.7%.

## Validity
- 82 runs, 468 calibrations on HumanEval+/MBPP+ with Qwen models only: at most 4% of splits with true risk above alpha (computed 31 Oct over `results/runs/humaneval+mbpp/*/summary.json`, tiers within t1 to t4).

## Table 1 (scripts/figures/mid_report.py; runs humaneval+mbpp-t1-t2-t3-t4-resample-agreement_selfconf-singles-k64, -subsets-k64-lb1, results/baselines/baselines-humaneval+mbpp-t1-t2-t3-t4.json)
- 32B best visible-passing answer: solved 82.0%, cost 12.5k, risk 0.105.
- Uncalibrated cascade (threshold 0.5): 82.3%, 6.0k, risk 0.125.
- Model Cascading for Code tuned: infeasible at 0.05 and 0.10; at 0.20 tuned on 74 of 100 halves, 78.7% / 15.3k, 66% above alpha, mean test risk 0.213.
- Bayesian self-escalation tuned: same; at 0.20 78.6% / 2.5k, 55%, mean test risk 0.214.
- Single model with calibrated abstention (best of four): 40.5 / 26.2 / 0 (32B); 72.6 / 9.7 / 2 (14B); 83.8 / 7.6 / 0 (14B).
- Model selection: 41.5 / 15.3 / 0; 69.0 / 8.7 / 1; 82.9 / 6.5 / 0. Sub-ladders (lean): 25.5 / 14.8 / 0; 62.3 / 8.5 / 0; 82.2 / 3.5 / 0. Oracle 93.7% / 5.7k.

## Table 2 (runs humaneval+mbpp-<t>-resample-<score>-shared-k64-sig)
- As printed in paper/mid/tables/signals.tex. At alpha = 0.20 the four signals are within 1.9 points of each other for every model (73.1 to 84.4% overall).

## Repair against resample (results/analysis/e4_repair_evalplus.json)
- Hidden-test success after a wrong answer, repair / fresh sample: 1.5B 2.2/20.3, 7B 8.3/23.2, 14B 12.3/17.0, 32B 16.9/9.8; after a runtime error: 10.2/20.0, 14.8/19.6, 13.5/17.2, 34.2/24.2.

## LiveCodeBench first look (results/tables/main.md, 1,054 problems)
- Model selection: 32.6 / 41.4 / 46.9% solved at alpha 0.05 / 0.10 / 0.20, 0% of splits above alpha; Model Cascading for Code and Bayesian self-escalation infeasible at every alpha.

## Efficiency (cost per solved task, test halves; humaneval+mbpp ...-singles-k64 and -subsets-k64-lb1 against calibrated-only-t4)
- Model selection relative to 32B with calibrated abstention: 0.57 (alpha 0.05), 0.33 (0.10), 0.47 (0.20). Sub-ladders: 0.90, 0.36, 0.25. (36.8k against 64.7k per solved task at 0.05.)

## Added 31 Oct (second draft)
- Best single model in hindsight against model selection: 72.6 vs 69.0 (alpha 0.10, +3.6), 83.8 vs 82.9 (0.20, +0.9) (Table 1).
- Model selection picks 14B in 52, 32B in 30, 1.5B in 11, 7B in 7 of 100 splits at alpha 0.05 (summary.json thresholds[chosen]).
- Shift (results/runs/livecodebench/livecodebench-t1-t2-t3-t4-resample-agreement_selfconf-shared-shift/shift.json): calibration window 7 May to 9 Sep 2023; five later windows of 175 to 176 problems up to 6 Apr 2025; calibrated once, risk at most 0.026 (alpha 0.05 and 0.10) and 0.143 (alpha 0.20), never above alpha; recalibrated on the previous window exceeds alpha once at 0.10 (0.114) and once at 0.20 (0.233) (not in the mid report).
- Kotte 2026: with base error mu > alpha, any valid method must abstain on at least (mu - alpha)/(1 - alpha) of inputs (checked in the PDF, Remark 5).
- Chen 2026 (resample or reroute): general Qwen2.5 7B/14B AWQ, 152 MBPP+ queries; fixed rerouting marginally better than fixed resampling (checked in the PDF).

## Signal quality (results/analysis/signals_evalplus.json, scripts/analysis/analysis_signals_evalplus.py; 20 samples per task, visible-passing samples)
- Visible-passing samples: 1.5B 7,128, 7B 9,070, 14B 9,491, 32B 9,721; wrong share 12.2, 12.1, 11.2, 11.1%.
- Self-rating at 100: 1.5B 100%, 7B 4.7%, 14B 54.1%, 32B 43.2%.
- AUROC agreement / log-prob / self-confidence / product: 1.5B 0.75/0.62/0.50/0.75; 7B 0.74/0.63/0.51/0.73; 14B 0.74/0.65/0.65/0.76; 32B 0.66/0.61/0.69/0.75.
- Wrong samples that a majority of their task's samples agree with: 53.1, 63.4, 66.6, 86.6%; mean agreement right/wrong 0.80/0.51, 0.87/0.61, 0.90/0.65, 0.95/0.83.
- Samples with agreement >= 0.95: 1.5B 3,172 (44%), 7B 5,632 (62%), 14B 6,509 (69%), 32B 8,152 (84%); wrong among them 6.3, 5.9, 5.6, 7.5%. Product >= 0.95: wrong 6.3, 5.0, 4.6, 7.0%.

## Certification slack (100 splits; 271 calibration tasks)
- Largest certifiable calibration error count (exact binomial, level delta / paths; 4 paths for model selection, 37 for sub-ladders): selection 6 / 17 / 41 errors (2.2 / 6.3 / 15.1%) at alpha 0.05 / 0.10 / 0.20; sub-ladders 4 / 13 / 36 (1.5 / 4.8 / 13.3%).
- Mean true risk of the chosen setting: selection 0.022 / 0.064 / 0.120 (max 0.039 / 0.103 / 0.128); sub-ladders 0.012 / 0.048 / 0.133.
- Answered (coverage) and precision: selection 43.9% / 75.7% / 94.7%, precision 0.949 / 0.913 / 0.876; sub-ladders 26.9% / 67.3% / 95.6%, precision 0.949 / 0.927 / 0.860.

## X22 medium-effort API on BigCodeBench (27 Nov; 396 tasks of data/bcb/subset_api400.json; results/runs/bigcodebench/*api_med*, results/ci/apimed-*-bcb.json)
- Pools, low against medium effort: pass@1 50.5 / 50.2%; any correct of 8 62.9 / 65.2%; silent failures 31.8 / 30.8%; hard pass@1 35.8 / 34.8% (1,168 samples each); rating AUROC 0.559 / 0.573; median output tokens 449 / 662 (scripts/analysis/report_pools.py, scripts/analysis/show_results.py ratings).
- Medium alone (agreement x self-confidence, kappa 64): 4.5 / 14.8 / 42.8% solved at alpha 0.05 / 0.10 / 0.20, cost 764.1k / 716.9k / 516.2k; agreement only 0 / 0 / 37.8%; self-confidence only 0 / 14.9 / 32.1%. Qwen 1.5B to 32B + medium: selection 1.6 / 15.7 / 43.9% (65.0k at 0.20), sub-ladders 1.1 / 3.6 / 36.7%, two-level 0.0 / 1.6 / 34.1%; Qwen 14B + medium selection 0.3 / 12.9 / 43.3%.
- Paired (200 resamples, 20 splits): medium minus low alone -4.3 [-9.4, +4.8] / -0.7 [-4.8, +6.9] / +9.3 [+1.0, +19.5] points, cost ratio 1.46 / 1.43 / 1.29; medium alone minus Qwen selection +2.8 [-0.9, +12.7] / +0.5 [-9.8, +10.5] / -2.6 [-13.5, +9.3], cost ratio 12.6 / 36.4 / 12.3.
- Validity: at most 3% of splits above alpha in the 9 runs.

## X23 input weight in the cost (29 Nov; scripts/experiments/costweight.sh; results/runs/*/*-k64-lb1-iw<w>; tracked summary paper/x23_costweight.csv)
- Model selection and lean sub-ladders, four Qwen tiers, agreement x self-confidence, kappa 64; input weight 0 / 0.1 / 0.3 / 1; 16 runs, at most 1% of splits above alpha.
- Solved share identical at every weight (HumanEval+/MBPP+ selection 41.5 / 69.0 / 82.9%, sub-ladders 25.5 / 62.3 / 82.2%; LiveCodeBench selection 32.6 / 41.4 / 46.9%, sub-ladders 29.9 / 39.7 / 46.3% at alpha 0.05 / 0.10 / 0.20).
- Sub-ladder cost over selection cost at weight 0 / 0.1 / 0.3 / 1: HumanEval+/MBPP+ alpha 0.20 0.57 / 0.54 / 0.50 / 0.47 (alpha 0.10: 0.98 / 0.97 / 0.97 / 0.95; alpha 0.05: 0.95 / 0.97 / 0.99 / 1.01); LiveCodeBench alpha 0.20 1.00 / 0.98 / 0.96 / 0.94 (alpha 0.10: 0.98 / 0.97 / 0.96 / 0.96; alpha 0.05: 0.85 at every weight).
- Model selection cost, HumanEval+/MBPP+ alpha 0.20: 4.9k / 6.5k / 9.8k / 21.2k.
