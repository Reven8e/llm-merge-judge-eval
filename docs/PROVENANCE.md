# Where each number comes from

Two kinds of numbers appear in the README.

- **[this repo]**: produced by a script in this repository on the published data. Check them with
  `python eval/run_eval.py --from-cache eval/results/<run>`, which must print
  "replay reproduces summary.json byte for byte", and with `python -m eval.report`.
- **[production]**: measured in my own production system, on pairs that are not published.
  They cannot be reproduced from this repo. I copied them from my private experiment notes and
  from the messages of the commits that shipped each change. I did not re-derive them for this
  repository. Treat them as reported results, not as checked ones.

Labels in these experiments came from a mix of an older hand-labelled set (labeller not
recorded), independent re-scoring and two blind reader agents. None of it is human ground truth.

## [production] numbers

| Figure | Date | Definition and denominator | What backs it |
|---|---|---|---|
| 2,535 comparisons, about 40% overridden, 49% of same-language merges blocked, 127 cross-language rescues, 0 false merges | 14 to 15 Jun 2026 | One shadow window of about a day, judge against live decisions. I cannot reconstruct how "false merge" was counted. | Message of the commit that enabled the judge |
| 0 of 21 same-language false merges; 1 of 46 cross-language false merges; cross-language recall 15 of 19 (13 to 15 across runs) | Jun 2026 | 21 same-language negatives, 46 cross-language negatives, 19 cross-language positives, from two internal fixtures | Message of the commit that added the judge, and a comment in its slow test |
| 59 of 224 repeated pairs flipped | 15 to 16 Jun 2026 | Pairs judged repeatedly at nearly unchanged similarity, before temperature was pinned to 0 | Experiment notes. No before/after re-check was recorded after the fix. |
| Cross-language recall 12 of 19 (0.632) | 24 Jun 2026 | A smaller open model as the judge, same 19 positives; the test floor is 0.65 | Experiment notes |
| 61% of story-merge calls repeated a "different" verdict within 24 hours; 0.6% of those later flipped | 2 to 9 Oct 2026 | One week of judge calls | A short analysis note |
| 4 vs 2 same-language and 2 vs 1 cross-language false merges | 9 Oct 2026 | Another candidate model against the current judge, second round, fixed pre-registered bars | A pre-registered experiment note |
| Accuracy 0.751 to 0.840; false merges 46 to 27; sibling-developments slice 0.580 to 0.768 (bar 0.80) | 3 Nov 2026 | 225 fresh pairs, same model, both arms judged in both orders. Labels: independent re-score, 12 disputes ruled by me | Experiment notes |
| Accuracy 0.818 to 0.857; wrong merges 28 to 19; 1 correct merge lost | 7 Nov 2026 | 203 fresh pairs. Labels: two blind readers who agreed on every pair | Experiment notes |
| 78%, 45%, 18% of pairs really translated on three days; 2 of 127 verdicts changed by the cleaner translation | 5 to 8 Nov 2026 | Hebrew-Arabic pairs | Experiment notes |
| When (A,B) said "same" and (B,A) said "different", the block was right on 30 of 53 (57%) | 9 to 10 Nov 2026 | Blind sample of 120 pairs from live traffic, stratified; two LLM raters agreed on 107 of 120 | Experiment notes. The two raters were the same model, so their agreement may overstate certainty. |
| 14 of 600 (2.333%) malformed unenforced vs 0 of 15,655 enforced, one provider; 0 of 600 vs 0 of 15,579, second provider | one probe, one day | Replies that returned bytes, one prompt template, panel-reading task with long free text. 13 of the 14 were repaired; all were the Hebrew abbreviation-quote case | Internal probe report. The raw reply files are not published because they contain article text. |
| 12 of 120 (10.0%) vs 1 of 120 (0.8%) | before and after one pipeline change | Articles missing a complete set of readings. **Not a failed-call rate.** Prompt wording and the enforced schema changed together, and a thinking-budget setting was sent but never confirmed to take effect. The Wilson intervals overlap. | Internal run files |

## Things I did not measure

- The share of all grouping decisions that reach the judge.
- An unparseable-reply rate for the judge on real traffic.
- A before/after check of the temperature-0 fix.
- Any dollar cost per call here: `eval/prices.json` is empty on purpose.
