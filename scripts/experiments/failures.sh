#!/bin/bash
# Failure analysis: which wrong programs do certified ladders still accept, how do they fail, and
# are they solvable at all? Model selection and sub-ladders (agreement x self-confidence, kappa =
# 64, Qwen 1.5B to 32B) on HumanEval+/MBPP+, LiveCodeBench and BigCodeBench. Needs the
# BigCodeBench environment, so run on the cluster:
#   sbatch -c 4 --mem=16G scripts/ada/cpu_job.sbatch scripts/experiments/failures.sh
# RESULTS.md: "Failure analysis".
source "$(dirname "$0")/common.sh"
Q=t1-t2-t3-t4-resample-agreement_selfconf
for b in humaneval+mbpp livecodebench bigcodebench; do
  for f in singles-k64 subsets-k64-lb1; do
    py scripts/analysis/analysis_accepted_failures.py --run $b-$Q-$f --workers 4 \
      --json results/analysis/accepted_failures_${b}_${f}.json
  done
done
echo ALLDONE
