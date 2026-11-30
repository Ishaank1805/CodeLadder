#!/bin/bash
# X14: paired task-level bootstrap intervals for the headline comparisons (A minus B;
# solved-share difference and cost ratio). Writes results/ci/<name>.json; print them with
# python scripts/analysis/show_results.py ci results/ci/*.json. RESULTS.md: "X14 confidence intervals".
source "$(dirname "$0")/common.sh"
Q=resample-agreement_selfconf
pair() { cl compare "$2" "$3" $ALPHAS --out "results/ci/$1.json"; }
pair ladders-vs-selection-evalplus humaneval+mbpp-t1-t2-t3-t4-$Q-subsets-k64-lb1 humaneval+mbpp-t1-t2-t3-t4-$Q-singles-k64
pair ladders-vs-selection-lcb livecodebench-t1-t2-t3-t4-$Q-subsets-k64-lb1 livecodebench-t1-t2-t3-t4-$Q-singles-k64
pair twolevel-vs-selection-lcb livecodebench-t1-t2-t3-t4-$Q-two_level-k64-lb1 livecodebench-t1-t2-t3-t4-$Q-singles-k64
pair api-ladders-vs-selection-evalplus humaneval+mbpp-t1-t2-t3-t4-api-$Q-subsets-k64-lb1 humaneval+mbpp-t1-t2-t3-t4-api-$Q-singles-k64-lb1
# E8 on the 400-problem LiveCodeBench subset (data/lcb/subset_api400.json, see api.sh).
A=-subset_api400
pair api-ladders-vs-api-alone-lcb livecodebench-t1-t2-t3-t4-api-$Q-subsets-k64-lb1$A livecodebench-api-$Q-shared-k64$A
pair api-ladders-vs-selection-lcb livecodebench-t1-t2-t3-t4-api-$Q-subsets-k64-lb1$A livecodebench-t1-t2-t3-t4-api-$Q-singles-k64-lb1$A
pair api-vs-qwen-selection-lcb livecodebench-t1-t2-t3-t4-api-$Q-singles-k64-lb1$A livecodebench-t1-t2-t3-t4-$Q-singles-k64-lb1$A
# E8 on the 400-task BigCodeBench subset (data/bcb/subset_api400.json, see api.sh).
pair api-vs-qwen-selection-bcb bigcodebench-t1-t2-t3-t4-api-$Q-singles-k64-lb1$A bigcodebench-t1-t2-t3-t4-$Q-singles-k64-lb1$A
pair api-alone-vs-qwen-selection-bcb bigcodebench-api-$Q-shared-k64$A bigcodebench-t1-t2-t3-t4-$Q-singles-k64-lb1$A
pair api-ladders-vs-selection-bcb bigcodebench-t1-t2-t3-t4-api-$Q-subsets-k64-lb1$A bigcodebench-t1-t2-t3-t4-api-$Q-singles-k64-lb1$A
# X22: medium reasoning effort against low effort and against Qwen selection (same 400-task subset).
if [ -d data/pools/bigcodebench/api_med ] || [ -n "${DRY:-}" ]; then
  pair apimed-vs-api-alone-bcb bigcodebench-api_med-$Q-shared-k64$A bigcodebench-api-$Q-shared-k64$A
  pair apimed-alone-vs-qwen-selection-bcb bigcodebench-api_med-$Q-shared-k64$A bigcodebench-t1-t2-t3-t4-$Q-singles-k64-lb1$A
fi
pair selfconf-vs-agreement-32b humaneval+mbpp-t4-$Q-shared humaneval+mbpp-t4-resample-agreement-shared
pair all7-vs-qwen-selection-evalplus humaneval+mbpp-t1-d1-t2-d2-t3-t4-d3-$Q-singles-k64-all7 humaneval+mbpp-t1-t2-t3-t4-$Q-singles-k64
pair all7-vs-qwen-selection-lcb livecodebench-t1-d1-t2-d2-t3-t4-d3-$Q-singles-k64-all7 livecodebench-t1-t2-t3-t4-$Q-singles-k64
pair pareto-vs-paths-lcb livecodebench-t1-t2-t3-t4-$Q-subsets-k64-lb1-pareto livecodebench-t1-t2-t3-t4-$Q-subsets-k64-lb1
pair lean-vs-full-budget-lcb livecodebench-t1-t2-t3-t4-$Q-subsets-k64-lb1 livecodebench-t1-t2-t3-t4-$Q-subsets-k64
# X12: agreement x P(True) against agreement x self-rating (same tiers, families and budgets).
R=resample-agreement_ptrue
pair ptrue-vs-rating-selection-evalplus humaneval+mbpp-t1-t2-t3-t4-$R-singles-k64 humaneval+mbpp-t1-t2-t3-t4-$Q-singles-k64
pair ptrue-vs-rating-ladders-lcb livecodebench-t1-t2-t3-t4-$R-subsets-k64-lb1 livecodebench-t1-t2-t3-t4-$Q-subsets-k64-lb1
pair ptrue-vs-rating-selection-lcb livecodebench-t1-t2-t3-t4-$R-singles-k64 livecodebench-t1-t2-t3-t4-$Q-singles-k64
pair ptrue-vs-rating-ds33b-evalplus humaneval+mbpp-d3-$R-shared-k64 humaneval+mbpp-d3-$Q-shared-k64
echo ALLDONE
