#!/bin/bash
# X23: does the assumed weight of input tokens in the size-weighted cost (default 0.1) change any
# conclusion? Model selection and lean sub-ladders over the four Qwen tiers, input weight 0 (output
# tokens only), 0.1 (default), 0.3 and 1 (all tokens equal). RESULTS.md: "X23 cost weight".
source "$(dirname "$0")/common.sh"
S="--score agreement_selfconf"
for w in 0 0.1 0.3 1; do
  for f in singles subsets; do
    ev --benchmark humaneval mbpp --tiers t1 t2 t3 t4 $S --family $f --abstain-factor 64 --lower-budget 1 --input-weight $w --tag=-k64-lb1-iw$w
    ev --benchmark livecodebench --tiers t1 t2 t3 t4 $S --family $f --abstain-factor 64 --lower-budget 1 --input-weight $w --tag=-k64-lb1-iw$w
  done
done
py scripts/analysis/summarize_costweight.py  # writes paper/x23_costweight.csv (tracked)
echo ALLDONE
