# Decision log (reports)

| Date | Decision | By | Why |
| --- | --- | --- | --- |
| 31 Oct | Mid report: research framing (questions and hypotheses from the proposal) | Ekansh | maps the results onto the proposal |
| 31 Oct | Mid report scope: what the proposal promised for 6 Nov (HumanEval+/MBPP+ with the four Qwen models, executor, scorer, first calibrated cascade, preliminary validity and signal results) plus a little more (first repair-or-resample and LiveCodeBench results); the rest is kept for the final paper and described as generated or running, analysis for the final | Ekansh | leave substantial new work for the final submission |
| 31 Oct | Title: the proposal's title, a catchier one for the final paper | Ekansh | continuity with the proposal |
| 31 Oct | Remaining work kept short (one paragraph), as the course page requires it | Ekansh | course page lists it as required |
| 31 Oct | Signal comparison promised by the proposal (agreement, log-probability, self-confidence, product) run for the four Qwen models on HumanEval+/MBPP+ (`scripts/experiments/scores.sh`, tag `-k64-sig`) | Ekansh | the proposal's H2 names these baselines; no current runs had log-probability or self-confidence alone |
| 31 Oct | Fig. 2 plots the true risk (all 542 tasks) of the setting chosen on each calibration half, not the test-half risk, so it matches the guarantee and the violation counts in Table 1 | Ekansh | test-half risk exceeds alpha in 7% of splits at alpha = 0.10 although the true risk does in 1% |
| 31 Oct | Report figures and tables are generated into `paper/mid/` by `scripts/figures/mid_report.py` (tracked), since `results/` is git-ignored | Ekansh | the report compiles from the repository |
| 31 Oct | References in `paper/refs.bib` are drafts until the reference audit | Ekansh | done 1 Nov: all 13 match their arXiv records |
| 31 Oct | Temporal shift (fourth question): one preliminary sentence in the mid report, no figure; the full study stays for the final | Ekansh | keep strong new results for the final |
| 31 Oct | Keep the web demo screenshot as the mid report's demonstration | Ekansh | course requires an initial demonstration |
| 31 Oct | Rewrite section by section after reading close papers (notes in paper/reading/); Table 1 redesigned; Fig. 3 labels improved | Ekansh | first draft read as messy |
| 31 Oct | Body four pages, references from page 5 | Ekansh | 4 pages plus references, as in most SE venues |
| 31 Oct | Discussion section added (execution agreement at scale; the price of searching more configurations); no dated plan in the report | Ekansh | use freed space; dates not wanted |
