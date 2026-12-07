# Harness reference

How to install, run and read the evaluation harness. The short story is in the
[README](../README.md); this page is the manual. Committed results live in `eval/results/`.

## Setup

Run it from a clone; the data files are read from the repository, not from an installed package.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # add ".[google]" or ".[openai]" for a live model
pytest                              # offline, a few seconds
ruff check .
```

## Layout

| Path | What it holds |
|---|---|
| `judge/` | schema, prompts (md5-pinned), reply parsing, transports (`callers.py`), the judge and its guardrails (`judge.py`) |
| `eval/` | dataset loader, metrics, run harness, report, cross-model and position-swap checks, data |
| `structured_lab/` | bounded JSON repair, reply census, invented replies |
| `tests/` | the offline suite |
| `docs/` | `DATA.md`, `STRUCTURED_OUTPUT.md` |

## The judge

`MergeJudge(caller, version=...)` returns a `Decision` and never raises on a model error.

| Version | Calls | Prompt |
|---|---|---|
| `v1` | 1 | older same-event wording |
| `v2` | 2: (A,B) then (B,A) | same-development wording, with publish times |
| `v2_who` | 2: (A,B) with `v2`, (B,A) with `v2_who` | the second call first names who did what in each excerpt |

Guardrails, checked in this order, each with a test:

1. Either article already shown to readers: no call, never merge (`blocked_served`).
2. Story already at `max_story_size`: no call (`size_cap`).
3. Per-run call budget spent: fail closed (`budget_exhausted`).
4. A failed or unparseable call: fail closed (`unparseable`, `provider_error`). An explicit
   "different" from the first order survives a failed second order.
5. Two-order versions merge only if both orders say "same". The first "different" ends the
   decision early unless early exit is switched off.
6. Cross-language "same" below `cross_lang_min_confidence` is downgraded to "different"
   (`low_confidence_cross_lang`, counted as an abstention). It applies to every version, `v1`
   included, so versions are compared under the same guardrails.

Every decision, including blocked ones, is appended to an audit log with no timestamps.

Transports: `PromptJsonCaller` parses the reply by hand (code fences and surrounding prose are
tolerated; one bounded repair handles an unescaped Hebrew abbreviation quote, and only when the
reply does not parse otherwise). `StructuredCaller` uses the provider's tool-call schema. Both
reject a verdict that is not a real boolean (the string `"false"` must not read as true), a
reply with `"refused": true`, and, for `v2_who`, a missing `a` or `b`, so the transports
accept the same replies and a comparison measures the transport. A model without tool support
fails the run at once instead of abstaining on every pair. The lenient `strict=False` parse is
kept only to pin the `bool("false")` trap in a test.

## Evaluating

```
python -m eval.run_eval --model google_genai:<model> --version v1,v2,v2_who \
    --transport both --position-swap
python -m eval.run_eval --model openai:<model> --transport prompt_json
python -m eval.run_eval --from-cache eval/results/<run>      # no key, no network
python -m eval.report                                         # writes eval/results/results.md
python -m eval.cross_model RUN_A RUN_B --version v2_who --transport prompt_json
python -m eval.bias_checks RUN --transport prompt_json
```

Use `python -m ...`; the modules are not meant to be run as scripts, except `eval/run_eval.py`.
Keys come only from the providers' standard environment variables. `--pairs` takes JSONL files
(a path is looked up from the working directory first, then from the repository root).

A run writes three files to `--out` (default `eval/results/<model>__<transport>`):

- `raw.jsonl`: every model call that was made, once;
- `decisions.jsonl`: one row per pair, version and transport, with `label`, `synthetic`,
  `transport` and `pass` (`main`, or `swap` for the position-swap pass);
- `summary.json`: the metrics, with floats rounded so it is stable across platforms.

How to read the numbers:

- `--from-cache DIR` replays `raw.jsonl` through the same code and must reproduce
  `summary.json` byte for byte. That is what makes a committed result checkable without paying
  for a model. If a prompt changed since the recording, the replay says which one.
- `calls_per_decision` counts the calls a decision made. Identical calls inside a run (`v2` and
  `v2_who` share their first order, and the swap pass repeats `v2`) are sent once and answered
  from memory, so `summary.json` also reports `unique_calls`, the calls that reached the model.
  A failed call is remembered too, which keeps a replay exact but means one transient failure
  is shared by every version that sends the same prompt; run again to retry.
- An abstention (unparseable reply, provider error, spent budget, cross-language downgrade) is
  counted as "no merge". The `reasons` column separates a parse failure from a guardrail.
- Real pairs and invented fixtures are scored together and also apart in the report. The
  fixtures probe the prompt's rules, so read the real-pair rows as the smoke test they are.
- The position swap is a consistency check, not accuracy. A pair whose first call failed has
  no second call, and counts as `unparseable`; it is never dropped from `n`.
- `cost_per_call_usd` stays `null` ("no price configured") until `eval/prices.json` has an entry
  for the model. Prices are never guessed.
- A run whose first three model calls all fail (for example a rejected key) stops with exit code
  2 and writes nothing. Error text is stored with API keys removed.

## Tests

`pytest` runs offline. A real LangChain fake chat model drives the transports (including real
tool calls for structured output); a scripted caller drives the judge. Prompt files are pinned
by md5, the dataset rules (excerpt length, https URLs, no paywalled outlets, date and ref format)
are enforced on every run, and the harness is tested end to end including the replay check.

## License

MIT for the code, prompts and invented data. The excerpts in `eval/data/real_pairs.jsonl`
remain the property of their publishers; see `docs/DATA.md`, including how to ask for removal.
