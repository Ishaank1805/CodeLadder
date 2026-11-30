# Report plan

Outlines for the mid-submission report (6 Nov, 4 pages) and the final paper (30 Nov, 8 pages, ACM), with the evidence for each section. Numbers come from [RESULTS.md](RESULTS.md) (summary, hypotheses table and figure map at the top); figures from `python scripts/figures/paper_figures.py results`, tables from `python scripts/figures/paper_tables.py results` (LaTeX in `results/tables/*.tex`). Positioning against prior work: [RELATED_WORK.md](RELATED_WORK.md). The framing for the final paper (research track or tool track) is still to be decided by the team; both outlines below work for either, the tool framing moving the demo and the policy export forward.

## Mid-submission (6 Nov, 4 pages)

Scope decided 31 Oct: report what the proposal promised for this point, plus a little more, and keep the rest for the final paper so that it shows substantial new work. Promised by 6 Nov (internal proposal timeline): the generation pass over HumanEval+/MBPP+ with all local tiers, the sandboxed executor, the scorer, a first calibrated cascade, preliminary results for H1 and H2, the report and the repository. Research framing (RQs and hypotheses).

Course requirements for this phase (https://karthikv1392.github.io/autose_course/projects/): a working prototype or the most important components; a reasonably stable architecture and a clear implementation plan; an initial demonstration on representative tasks; preliminary results including known failures and limitations; remaining work and changes to the proposal. One 4-page progress report with the GitHub link (meaningful commit history). Questions to the TAs by 4 Nov (none answered within 48 h of a deadline).

Rule for held-back work: the repository and the viva show everything, so held-back work is described as generated or running with analysis for the final, never as not started.

| Section | Length | Content | Evidence |
| --- | --- | --- | --- |
| 1. Introduction | 0.5 page | Code that passes the visible tests can still be wrong (silent failures on HumanEval+/MBPP+: 8 to 16% of visible-passing code even at 32B and 120B). Free models of very different cost. Goal: accept code only when the share of accepted-but-wrong answers is provably at most α, at the lowest cost, otherwise abstain. Research questions RQ1 to RQ4 from the proposal; contributions so far | E8 / 32B pool statistics; proposal |
| 2. CodeLadder | 1 page | Architecture: rungs from the cheapest model up; per rung draw, run visible tests and probe inputs in the sandbox, score (behavioural agreement x self-confidence), then accept, resample, repair, escalate or abstain. Learn-then-Test calibration of the thresholds (fixed sequence); cost objective with the price of abstaining κ; replay of cached pools. The guarantee in one sentence and its assumption (exchangeability) | `fig_system`; `controller.py`, `calibrate.py`, `executor.py` |
| 3. Setup and demonstration | 0.5 page | HumanEval+ and MBPP+ (542 tasks), Qwen2.5-Coder 1.5B, 7B, 14B, 32B on the Ada cluster (vLLM); 20 samples per task, repair chains; 100 random calibration/test halves, δ = 10%, α in {0.05, 0.10, 0.20}; metrics: realised risk and share of splits above α, solved share, cost. The demo on representative tasks (one screenshot of the player) | PLAN.md sections 1 and 3; `codeladder demo` |
| 4. Preliminary results | 1.25 pages | RQ1 (H1): the guarantee holds on HumanEval+/MBPP+ for every tier and family; uncalibrated cascades (FrugalGPT-style threshold, Model Cascading for Code, Bayesian self-escalation) exceed α. RQ2 (H2): agreement alone collapses for strong models at strict α; agreement x self-confidence is far better (32B: +40.8 points at α = 0.05). A bit more: first results for RQ3 (resample beats repair up to 14B; repair helps at 32B) and a first look at LiveCodeBench (four Qwen tiers: the guarantee holds; coverage is much lower). Cost against the largest model alone (the proposal's efficiency criterion) | Table `main` (HumanEval+/MBPP+ rows, Qwen only); `fig_validity` restricted to HumanEval+/MBPP+ or `fig_baselines`; E4 numbers for RQ3 |
| 5. Known failures and limitations | 0.25 page | Coverage collapses at α = 0.05 with weak signals; MBPP+ keeps a floor of confidently wrong code at every size; the efficiency target (30% cheaper than the largest model at α = 0.05) is met against the calibrated 32B (43% less per solved task), while ladders save cost beyond model selection only at loose α; the certificate is only as strong as the hidden tests; one hardware setup | RESULTS.md summary items 3, 7, 9 |
| 6. Changes, status and remaining work | 0.5 page | Changes to the proposal: a second model family (DeepSeek-Coder) and a fourth benchmark (BigCodeBench) added, API tier on gpt-oss-120b, α = 0.20 added to the submitted α in {0.05, 0.10} (at α = 0.05 few tasks can be certified). Generated and running, analysis for the final: LiveCodeBench in full and the shift study (H4), DeepSeek-Coder, BigCodeBench, the API tier. Remaining work for the final: see the list below | PLAN.md, STATUS.md |

Figure and table budget: the system diagram, one plot, one or two tables. Repository link and commit history are part of the submission.

Kept for the final paper (finished or running, not in the mid report beyond one line): H4 temporal shift; conditional risk by difficulty (X7); the cheap-share law and price sweeps (X13); P(True) (X12); Trust or Escalate and the other guaranteed baselines (X16); oracle sensitivity (X17); the learned router (X9) and the learned repair-or-resample policy (X4); bootstrap intervals (X14); stress inputs (X2); energy (E6); DeepSeek-Coder (X1, X10); BigCodeBench (X18); the API tier (E8, X3, X11); the tool (X15) and the interactive demo.

New work for the final (decided 31 Oct, only what adds to the paper): done, the failure analysis of accepted wrong code (RESULTS.md, 31 Oct; `paper/failure_coding.md`, to be double-coded by a second team member), live end-to-end latency with `codeladder live-run`, and certifying a ladder on one's own tasks (`data/tasks/<name>.jsonl`, README); energy per solved task is already measured (E6) and only needs reporting; to do, the API tier completed (BigCodeBench ladders; all of LiveCodeBench as quota allows). Dropped: prospective validation (LiveCodeBench has published no problems after April 2025, and the shift study already covers the question) and per-signal ablations (Table 2 and P(True) already answer them).

## Final paper (30 Nov, 8 pages plus references, ACM)

| Section | Content | Evidence |
| --- | --- | --- |
| 1. Introduction | Problem, the certified multi-action ladder, headline findings (guarantee holds; cheap-share law; guaranteed baselines; oracle sensitivity) | summary of findings |
| 2. Background and related work | Learn-then-Test and conformal risk control; cascades and routing (FrugalGPT, Model Cascading for Code, RouteLLM); guaranteed abstention (Task Abstention for code, Trust or Escalate); self-evaluation (P(True), verbalised confidence); repair versus resample | RELATED_WORK.md |
| 3. CodeLadder | Controller, scores (agreement, ratings, P(True), stress inputs for stdin), calibration families, κ, lower-tier budget, policy export | code; X15 |
| 4. Experimental setup | Four benchmarks (BigCodeBench added), seven local models plus the API tier, splits, metrics, energy measurement, compute | PLAN.md; X18 setup section |
| 5. Results | RQ1 validity (`fig_validity`, `fig_baselines`, table `main`); RQ2 signals (`fig_ptrue`, `fig_stdin`, table `signals`); RQ3 actions (`fig_repair`, X4); RQ4 shift (`fig_shift`) and conditional risk (`fig_conditional`); when ladders pay (`fig_economics`, table `economics`, `fig_router`); against guaranteed baselines (`fig_guaranteed`); significance (`fig_ci`, table `ci`); oracle sensitivity (`fig_oracle`, table `oracle`); energy (`fig_energy`) | figure map in RESULTS.md |
| 6. The tool | `export-policy`, `solve`, the interactive demo; how a practitioner certifies a ladder for their own tasks | X15; `codeladder demo` |
| 7. Threats to validity | Exchangeability and shift; oracle strength (X17); benchmark contamination; one hardware setup and free-tier API limits; prices as token counts | X17, E5, X7 |
| 8. Conclusion | | |
| AI-use disclosure | Required by the course; from `docs/AI_USAGE_LOG.md` (kept locally) | |

## To prepare before writing

- [x] System diagram of the ladder and the calibration (`scripts/figures/diagram.py`, `results/figures/fig_system.{pdf,png}`; for both reports and the demo video).
- [x] Demo video made and in the repository (`docs/demo/`); X22 evaluated (RESULTS.md, 27 Nov).
- [ ] Choose the template and set up the LaTeX project for the final paper (the mid report's ACM setup in `paper/mid/` can be reused); tables in `results/tables/*.tex` are ready to `\input`.
- [x] Mid-submission figures: decide between `fig_guaranteed` and `fig_validity` + `fig_shift` for the single plot slot.
- [x] After 40599 (X12 32B): regenerate figures and tables, update the X12 section and the hypotheses table (H2).
- [x] After the BigCodeBench pools: `scripts/experiments/bigcodebench.sh`, then X18 results in RESULTS.md and the summary.
- [x] Final paper only: the API tier on LiveCodeBench and BigCodeBench (E8 / X3 / X11): 400-problem and 400-task subsets done; the medium-effort run (X22) is generated and awaits evaluation.
