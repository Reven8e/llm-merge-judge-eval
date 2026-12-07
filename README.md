# llm-merge-judge-eval

How I evaluated a small LLM judge before it was allowed to act, and what the judge looks like with its guardrails.

**The problem.** News outlets, in Hebrew, Arabic and English, report the same event in different words and at different times. A grouping system has to decide whether two excerpts are the same *development* (one incident, statement or decision), not just the same topic. Deterministic code makes most of that decision. This repo is about the part that is not deterministic: one LLM call on the borderline pairs.

**Read this first.**
- The labeled set is small: 10 real pairs and 20 invented ones. Every accuracy below has a wide interval, and most gaps between rows are one or two pairs.
- Numbers marked **[production]** were measured in my production system, on pairs that are not published. They cannot be reproduced from this repo. Each has its date and definition in [docs/PROVENANCE.md](docs/PROVENANCE.md).
- Numbers marked **[this repo]** come from the committed runs in `eval/results/` and can be checked without a key (see "Run it").

## Why an LLM only at the edge

Deterministic steps (keywords, embeddings, similarity thresholds) place most articles. A pair reaches the judge only when those steps cannot tell. That keeps cost and latency down and keeps the model's mistakes in a small place that can be audited. I have no measured share of decisions that reach the judge, so I do not state one.

The judge is wrapped in code, not trusted:

| Guardrail | Why it exists |
|---|---|
| Both orders must say "same" (A,B, then B,A); the first "different" ends the decision | the first order usually already says different; the second order catches position bias |
| Confidence floor on a cross-language "same" | translation noise makes cross-language answers less reliable |
| Per-run call budget; a spent budget fails closed (no merge) | a runaway loop may cost money only up to a cap |
| A story already shown to readers is never merged | a shown story must not change silently |
| Size cap on merged stories | bounds the damage of one wrong merge |
| An unparseable or failed reply fails closed | an error must never become a merge |
| Audit log of every decision, including blocked ones | every merge must be explainable afterwards |

All of it is in `judge/judge.py`, and each guardrail has a test. I injected 18 defects into a copy of the repo, one at a time (for example: the served-story check removed, the budget never decremented, one order accepted as enough), and a test failed every time.

## How it was evaluated before it could act

1. **Labeled pairs.** A hand-labelled set from June 2026. Who labelled it is not recorded, so I treat the labels as my reading, not ground truth. It is not published, because it holds article bodies.
2. **Shadow mode.** The judge ran beside the live system for about a day, and its answers were compared with the live decisions before it was switched on **[production]**. The enabling commit records 2,535 comparisons, about 40% overridden, 49% of same-language merges blocked and 127 cross-language rescues, and reports 0 false merges. I cannot reconstruct how false merges were counted, so read that as a claim, not a measurement.
3. **Enforce, then experiments on fresh pairs** (table below).

## Results

**Data for these runs [this repo].** 30 pairs: 10 real pairs from 15 real articles (2 same-event, 8 different; see [docs/DATA.md](docs/DATA.md)) and 20 invented pairs (8 same, 12 different). Two models, three prompt versions, two transports, one run each, early exit on.

- `v1`: one call, the original "same event" prompt.
- `v2`: two calls, (A,B) and (B,A), with a "same development" prompt that reads publish times.
- `v2_who`: as `v2`, but the second call first names who did what in each excerpt. This is the production configuration.
- `prompt_json` asks for JSON in the prompt and parses it by hand (what production does). `structured` uses LangChain `with_structured_output` with a Pydantic schema (a reference version written for this repo).

Models: `gemini-3.1-flash-lite`, the model the production judge runs on, at temperature 0; and `gpt-6-luna` at its default temperature, because it rejects 0. Cost per call is **n/a**: I have not configured prices and the harness never guesses them. Tokens are the mean per call.

Accuracy has a 95% Wilson interval. Precision, recall and F1 are for "merge". "Abstained" is the share of decisions that failed closed.

**`v1`**

| model | transport | accuracy | precision | recall | F1 | abstained | calls/decision | latency p50 | tokens in/out |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | prompt_json | 0.867 [0.703, 0.947] | 0.750 | 0.900 | 0.818 | 0.000 | 1.00 | 0.69 s | 169 / 12 |
| gemini-3.1-flash-lite | structured | 0.867 [0.703, 0.947] | 0.750 | 0.900 | 0.818 | 0.000 | 1.00 | 0.76 s | 169 / 14 |
| gpt-6-luna | prompt_json | 0.833 [0.664, 0.927] | 0.692 | 0.900 | 0.783 | 0.000 | 1.00 | 1.13 s | 158 / 77 |
| gpt-6-luna | structured | 0.833 [0.664, 0.927] | 0.692 | 0.900 | 0.783 | 0.000 | 1.00 | 1.26 s | 224 / 80 |

**`v2`**

| model | transport | accuracy | precision | recall | F1 | abstained | calls/decision | latency p50 | tokens in/out |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | prompt_json | 0.900 [0.744, 0.965] | 0.818 | 0.900 | 0.857 | 0.000 | 1.43 | 0.62 s | 506 / 12 |
| gemini-3.1-flash-lite | structured | 0.967 [0.833, 0.994] | 0.909 | 1.000 | 0.952 | 0.000 | 1.43 | 0.70 s | 506 / 16 |
| gpt-6-luna | prompt_json | 0.967 [0.833, 0.994] | 1.000 | 0.900 | 0.947 | 0.000 | 1.30 | 1.02 s | 484 / 78 |
| gpt-6-luna | structured | 0.967 [0.833, 0.994] | 1.000 | 0.900 | 0.947 | 0.000 | 1.30 | 1.11 s | 556 / 74 |

**`v2_who`**

| model | transport | accuracy | precision | recall | F1 | abstained | calls/decision | latency p50 | tokens in/out |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | prompt_json | 1.000 [0.886, 1.000] | 1.000 | 1.000 | 1.000 | 0.000 | 1.43 | 0.69 s | 526 / 20 |
| gemini-3.1-flash-lite | structured | 0.967 [0.833, 0.994] | 1.000 | 0.900 | 0.947 | 0.000 | 1.43 | 0.70 s | 526 / 29 |
| gpt-6-luna | prompt_json | 0.967 [0.833, 0.994] | 1.000 | 0.900 | 0.947 | 0.000 | 1.30 | 1.18 s | 499 / 100 |
| gpt-6-luna | structured | 0.967 [0.833, 0.994] | 1.000 | 0.900 | 0.947 | 0.000 | 1.30 | 1.20 s | 576 / 100 |

How to read this:
- Both two-order versions beat `v1` on both models in this set, and the cases they fix are the ones the `v2` prompt was written for (see "What still fails"). The intervals overlap heavily. I would not call any gap between `v2` and `v2_who`, or between the two transports, real: one or two pairs decide each row, and each configuration was run once.
- 0 of 404 calls failed or were unparseable, under either transport. That cannot show a benefit of structured output (see the structured-output section).
- Real pairs and invented pairs are also scored apart in `eval/results/results.md`.

### What changed between versions in production **[production]**

| When | Change | Measured result | Notes |
|---|---|---|---|
| Jun 2026 | `v1` judge placed in front of the merge step; checked on a hand-labelled set before shipping | 0 of 21 same-language false merges; 1 of 46 cross-language false merges; cross-language recall 15 of 19, varying between 13 and 15 of 19 across runs | labeller not recorded; set not published |
| 16 Jun 2026 | temperature 0 and a fixed seed | before the change, 59 of 224 repeated pairs had flipped between "same" and "different" | no before/after check was recorded after the fix |
| 24 Jun 2026 | a smaller open model tried as the judge | cross-language recall 12 of 19 (0.632), below the 0.65 floor | rejected |
| 2 to 9 Oct 2026 | analysis of one week of judge calls | 61% of story-merge calls repeated a "different" verdict within 24 hours, and 0.6% of those repeats later flipped to "same" | led to a cheaper cache setting |
| Oct 2026 | another candidate model, second round | more false merges than the current judge (4 vs 2 same-language, 2 vs 1 cross-language) | rejected |
| 3 Nov 2026 | `v2` prompt, publish times in the input, both orders | accuracy 0.751 to 0.840 on 225 fresh pairs; false merges 46 to 27 | independent re-score; 12 disputes ruled by me; the "sibling developments" slice stayed under its bar (0.768 vs 0.80) |
| 7 Nov 2026 | the second call uses the `who` prompt | accuracy 0.818 to 0.857 on 203 fresh pairs; wrong merges 28 to 19; one correct merge lost | two blind readers agreed on every pair |
| 8 Nov 2026 | stop translating Hebrew-Arabic pairs before judging | a cleaner translation changed 2 of 127 verdicts, so the translation step was dropped | the share of pairs actually translated had varied between 18% and 78% across three days |

I have no blind accuracy for `v1` on live traffic. The first live figure I have is the 3 Nov one.

## Cross-model check and position-swap test

**Cross-model agreement [this repo]** (`gemini-3.1-flash-lite` vs `gpt-6-luna`, same 30 pairs, Cohen's kappa on the merge decision):

| version | transport | raw agreement | kappa | pairs they disagree on |
|---|---|---|---|---|
| v1 | prompt_json | 0.833 | 0.658 | real-02, syn-02, syn-06, syn-09, syn-19 |
| v2 | prompt_json | 0.933 | 0.851 | syn-04, syn-17 |
| v2_who | prompt_json | 0.967 | 0.923 | real-02 |
| v2_who | structured | 1.000 | 1.000 | none |

Agreement is not accuracy: two models can agree and both be wrong, and kappa on 30 pairs is noisy.

**Position swap [this repo].** Each pair judged (A,B) and (B,A) with the same prompt, both orders always called:

| model | transport | flip rate | (A,B) same, (B,A) different | (A,B) different, (B,A) same |
|---|---|---|---|---|
| gemini-3.1-flash-lite | prompt_json | 0.100 | 2 | 1 |
| gemini-3.1-flash-lite | structured | 0.067 | 2 | 0 |
| gpt-6-luna | prompt_json | 0.033 | 0 | 1 |
| gpt-6-luna | structured | 0.000 | 0 | 0 |

In production the second order is not free **[production]**. On a blind sample of 120 pairs, when (A,B) said "same" and (B,A) said "different", the block was right on 30 of 53 (57%), so 23 were blocked wrongly. The second order trades recall for precision. I accept that trade because a wrong merge costs more than a missed one.

## What still fails

All five are from the committed runs **[this repo]**. Pair ids refer to `eval/data/`.

1. **`real-02`** (label: same). One outlet writes "a stormy night in the Middle East, the US and Iran exchanged strikes". Another reports the strike itself, about 20 targets. The judge said "different" in 8 of the 12 model, version and transport runs. The label is arguable: one is an overview and the other a detail.
2. **`syn-04`** (label: different). An outage figure refreshed 23.5 hours later (about 3,000 households, then about 450). `v1` merged it on both models, and `v2` on Gemini with prompt JSON. `v2_who` and the structured `v2` got it right.
3. **`syn-17`** (label: different). The same next-day figure refresh, across Hebrew and English. Merged by `v1` on both models and by both Gemini `v2` transports.
4. **`syn-06`, `syn-09`** (label: different). A partial count and a live score, each followed by a final result that reverses it. `gpt-6-luna` with `v1` merged both. No `v2` run did, and `v1` does not see publish times.
5. **`syn-02`** (label: same). An opinion piece about a decision reported elsewhere. `gpt-6-luna` with `v1` called it different. Every `v2` run got it right.

Three of the five are time-based, and I wrote the invented cases to probe the `v2` time rules. The real pairs carry only a day, not a time, so those rules cannot be tested on real data here.

## Structured output: what is and is not shown

Details are in [docs/STRUCTURED_OUTPUT.md](docs/STRUCTURED_OUTPUT.md). In short:

- **[this repo]** 0 of 404 live calls failed or were unparseable, on either transport. With 202 calls per transport, the 95% upper bound on a failure rate is about 1.5%. That cannot tell the transports apart.
- **[this repo]** `structured_lab/` shows the mechanism offline: a bounded repair that fixes one failure class only (an unescaped quote inside a Hebrew abbreviation such as צה"ל), never touches a reply that already parses, and never changes a value.
- **[production, a different pipeline]** On one provider, 14 of 600 replies (2.333%) were malformed without an enforced schema, and 0 of 15,655 with one. Thirteen of the 14 were repaired, and all were that same Hebrew abbreviation case. A second provider showed 0 of 600 and 0 of 15,579, which is weak evidence. That task has long free-text fields, unlike the judge.
- **A figure I do not use.** "Failed calls fell from 10% to 0.8%" exists in my notes, but it measures something else: the share of 120 articles that lacked a complete set of readings (12 of 120, then 1 of 120). The prompt and the enforced schema changed together, so it does not isolate structured output, and it is not a failed-call rate.
- The judge's own reply is a boolean and a number. Only the `who` reply carries free text (two short English strings). That is one reason it sees so few parse failures. The legacy trap where the string `"false"` parses as true is pinned by a test.

## Not in the judge code

- Judge spend is held to a daily budget by measurement. The judge code has no spend cap: the budget here counts calls, not dollars.
- A judge failure on a cross-language pair fails closed. An earlier version fell back to raw similarity when the judge was unavailable, and merged two unrelated stories. That fallback was removed.

## Run it

Python 3.11 or newer. The tests and the committed results need no key and no network.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest                    # 269 tests, offline, a few seconds
ruff check .

# reproduce the committed numbers: no key, byte-for-byte check against summary.json
python eval/run_eval.py --from-cache eval/results/google_genai-gemini-3.1-flash-lite__both
python eval/run_eval.py --from-cache eval/results/openai-gpt-6-luna__both
python -m eval.report     # regenerates eval/results/results.md

# run it with your own key (about 200 short calls per model)
pip install -e ".[google]"      # or ".[openai]"
export GOOGLE_API_KEY=...       # or OPENAI_API_KEY
python eval/run_eval.py --version v1,v2,v2_who --model google_genai:<model> \
    --transport both --position-swap
python -m eval.cross_model RUN_A RUN_B --version v2_who --transport prompt_json
```

A model that rejects temperature 0 needs `--temperature default`. A new run will not match the committed numbers exactly, because model output varies between runs. That is why the committed runs are replayable. More options are in [docs/HARNESS.md](docs/HARNESS.md).

## Data and licence

`eval/data/real_pairs.jsonl` holds short excerpts (the first clause or sentence, at most 200 characters, verbatim) from 15 real articles, each with its outlet, URL and day so you can check it. They remain their publishers' property and are included only as short quotations for evaluating a classifier. There are no article bodies and no images. Arabic excerpts are shown in the original, without translation. To ask for removal, open an issue. Details are in [docs/DATA.md](docs/DATA.md).

Code, prompts and invented data are MIT licensed. The prompts are the production prompts byte for byte, and their md5 hashes are pinned in a test.

## Context

I built this judge as one part of [Bein Hakotarot](https://beinhakotarot.co.il), a site that compares how Israeli outlets cover the same story.
