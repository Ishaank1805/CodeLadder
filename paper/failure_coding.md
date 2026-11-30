# Failure coding: wrong code accepted by certified ladders

Source: `scripts/analysis/analysis_accepted_failures.py` (batch `scripts/experiments/failures.sh`), output `results/analysis/accepted_failures_<benchmark>_<family>.json`. Each case is the accepted program, the first hidden test it fails, and the task statement. One coder so far (to be double-coded by a second team member before the final paper).

Categories:
- **Unstated input**: the failing hidden input lies outside what the task statement describes (empty, negative, a float where an integer is meant, a different shape), and the reference solution's behaviour there is a choice the statement does not make.
- **Reference convention**: on ordinary inputs, the reference reads the statement differently from its plain reading.
- **Bug**: the program is wrong for the task as stated (logic, precision, performance).

## HumanEval+/MBPP+, model selection, alpha = 0.05 (14B, threshold 0.9): 33 tasks

| Task | Category | Note |
| --- | --- | --- |
| HumanEval/124 | Reference convention | reference accepts 02-29 in any year; the program checks leap years |
| HumanEval/141 | Reference convention | reference treats non-ASCII letters as letters ('éxample.exe') |
| HumanEval/154 | Unstated input | two empty strings |
| HumanEval/22 | Reference convention | reference excludes True/False from "integers" |
| HumanEval/39 | Bug | too slow for n = 12 |
| HumanEval/76 | Unstated input | negative x and n |
| Mbpp/113 | Unstated input | empty string, reference returns None |
| Mbpp/119 | Unstated input | empty array |
| Mbpp/130 | Bug | tie between most frequent items resolved differently |
| Mbpp/137 | Unstated input | all zeros, reference returns inf |
| Mbpp/161 | Unstated input | unhashable mixed elements |
| Mbpp/223 | Unstated input | empty array with n = 1 |
| Mbpp/267 | Unstated input | float argument 1e6 |
| Mbpp/435 | Unstated input | negative number, reference gives 7 for -987 |
| Mbpp/451 | Reference convention | "remove all whitespaces" keeps newlines and tabs |
| Mbpp/459 | Reference convention | "remove uppercase" also removes punctuation |
| Mbpp/471 | Bug | single element not reduced modulo n |
| Mbpp/566 | Bug | float division loses precision on large integers |
| Mbpp/577 | Unstated input | float argument 2.5 |
| Mbpp/589 | Unstated input | negative range |
| Mbpp/619 | Reference convention | punctuation kept in place, digits moved |
| Mbpp/620 | Bug | duplicates break the subset recurrence |
| Mbpp/630 | Unstated input | three-element coordinate |
| Mbpp/74 | Reference convention | reference checks the mapping in one direction only |
| Mbpp/741 | Unstated input | empty string, reference returns True |
| Mbpp/743 | Unstated input | empty list |
| Mbpp/77 | Unstated input | negative number (program loops) |
| Mbpp/771 | Unstated input | empty expression, reference returns False |
| Mbpp/792 | Reference convention | counts only some nested lists |
| Mbpp/800 | Reference convention | "remove all whitespaces" keeps newlines |
| Mbpp/803 | Unstated input | negative number |
| Mbpp/806 | Unstated input | no uppercase letters |
| Mbpp/99 | Unstated input | negative number, reference returns '-101' |

Totals: unstated input 19, reference convention 9, bug 5 (28 of 33 tasks, 85%, involve behaviour the statement does not determine).

## BigCodeBench, model selection, alpha = 0.10 (14B, threshold 0.9): random sample of 25 of 90 tasks (seed 0)

BigCodeBench's hidden tests are unit-test methods, so two subcategories are added: unstated exception (the test expects an exception, or a specific exception type, that the docstring does not state) and unstated convention (exact names, labels, formats or random-number call order that the docstring does not fix).

| Task | Category | Note |
| --- | --- | --- |
| BigCodeBench/1114 | Unstated convention | departments with zero employees must appear with an empty list |
| BigCodeBench/1112 | Unstated convention | CSV header 'Time', the program writes 'Timestamp' |
| BigCodeBench/309 | Bug | scales across inner lists although the example scales each list |
| BigCodeBench/512 | Unstated exception | KeyError expected for an invalid column; the program raises ValueError |
| BigCodeBench/199 | Unstated exception | ValueError expected for a city without time zone; KeyError raised |
| BigCodeBench/115 | Reference convention | entropy of the raw values rather than of their distribution |
| BigCodeBench/296 | Bug | stated: an empty DataFrame returns an empty chart; the program crashes |
| BigCodeBench/890 | Bug | stated: an empty file returns an empty DataFrame; the program crashes |
| BigCodeBench/486 | Bug | stated: timestamps on the x axis; epoch numbers plotted |
| BigCodeBench/675 | Bug | random file names collide (99 files for 100) |
| BigCodeBench/535 | Unstated exception | an invalid seed must raise; random.seed accepts strings |
| BigCodeBench/85 | Unstated convention | line labels without units expected |
| BigCodeBench/569 | Unstated exception | TypeError expected for a non-function; AttributeError raised |
| BigCodeBench/970 | Bug | stated: all-zero input gives zero cumulative probability; NaN returned |
| BigCodeBench/1033 | Bug | column names given by the example (a, b, c) not used |
| BigCodeBench/394 | Unstated convention | seeded output depends on which random calls are made |
| BigCodeBench/229 | Unstated convention | seeded output must not depend on the current time |
| BigCodeBench/1077 | Bug | stated: absolute differences; signed differences averaged |
| BigCodeBench/469 | Bug | stated: count every possible grade; zero counts dropped |
| BigCodeBench/493 | Unstated exception | TypeError expected for non-string team names |
| BigCodeBench/23 | Unstated exception | ValueError expected for two empty lists |
| BigCodeBench/526 | Unstated input | empty input file must give an empty DataFrame |
| BigCodeBench/252 | Reference convention | the docstring's rule for the colour of the sixth series is unclear |
| BigCodeBench/935 | Reference convention | the docstring says raise for non-alphabetic input; the test wants an empty frame for '' |
| BigCodeBench/865 | Unstated input | the test passes a malformed four-element tuple |

Totals: unstated exception 6, unstated convention 5, reference convention 3, unstated input 2, bug 9 (16 of 25, 64%, involve behaviour the docstring does not determine; most bugs miss a requirement the docstring does state).

## LiveCodeBench (quantitative only)

Model selection at alpha = 0.05 (32B, threshold 0.8): 55 tasks with accepted wrong code; 30 fail by timeout, most on large hidden inputs (35 of 55 failing inputs tagged large), 18 by wrong output, 7 by crash; no model solves 27 of the 55 tasks; most samples behave like the accepted program on 53. The residual error on LiveCodeBench is mainly correct-but-too-slow code on hard problems, as found for stdin silent failures (X2).
