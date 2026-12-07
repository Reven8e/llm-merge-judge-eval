# Structured-output reliability lab

A small, offline lab for one question: when a model is asked for JSON, how often does the
reply fail to be a usable answer, and what can code safely do about it?

Run it with `python -m structured_lab.run_census`. It needs no keys and no network.

## What is in the lab

- `structured_lab/cases.jsonl`: 32 invented replies (no article text), each with an expected
  class. They cover clean JSON, code fences, prose before the object, Hebrew abbreviation
  quotes (gershayim) in the actor strings, truncation, a string where a boolean belongs, a
  confidence given as a string, an empty reply, refusal prose, and a refusal flag.
- `structured_lab/census.py`: puts every reply in exactly one class: `ok`, `repaired`,
  `malformed_json`, `wrong_type`, `missing_field`, `refused_or_contradiction`. Counts come
  with 95% Wilson intervals.
- `structured_lab/repair.py`: the only repair, deliberately narrow.

## The one repair, and why it is bounded

Hebrew writes abbreviations with a double quote inside the word. A model that copies that
into a JSON string without escaping it produces invalid JSON. A real JSON delimiter is never
flanked by letters on both sides, so "an ASCII quote between two Hebrew letters" is
unambiguous. The repair:

- never runs on text that already parses (it returns `None`);
- only inserts a backslash before such a quote, so no value is guessed or changed;
- returns `None` unless the result parses as a JSON object;
- caps the input size and the number of edits.

Everything else stays unreadable and the judge fails closed. Negative cases in
`cases.jsonl` (a quote next to Latin letters or digits, a second syntax error, too many
edits) pin that. A repaired reply is flagged, so it is never counted as a clean one.

## The legacy trap

Reading the verdict with `bool(value)` is wrong: `bool("false")` is `True`. A model that
answers `"same_development": "false"` would then be read as "same story". The strict parser
requires a real boolean and reports `schema_violation` otherwise; the lenient mode exists
only so a test can document the trap.

## What this lab does not show

The rates printed by `run_census` describe 32 hand-written cases. They are not a reliability
estimate for any model.

This repo's merge judge has no measured unparseable-reply rate from real traffic. The committed
live run (`eval/results/`) sent 404 calls to two models, 202 per transport, and every reply
parsed under both prompt-JSON and provider-enforced schema: 0 failures. With 0 failures in 202
calls the 95% upper bound on a transport's failure rate is about 1.5% (the "rule of three":
3 / 202). That rules out a rate like the 2.3% below, but it cannot separate the transports
from each other. There is also a reason to expect few failures here: the judge's reply is a
boolean and a number, with no free Hebrew text where an abbreviation quote could break the JSON.
Only the `who` reply carries two short English strings.

## Figures from a different experiment

The numbers below come from a separate experiment on a different pipeline (a paid probe on
one prompt template and one day's corpus), not reproducible from this repo. They are
context for why the lab exists, not results of this code, and they are specific to that
template and that provider setup.

- With a provider-enforced JSON schema, 0 of 15,655 replies were malformed. Without
  enforcement, on the same provider, 14 of 600 (2.333%) were.
- The same probe on a second provider saw 0 of 600 malformed without enforcement, against
  0 of 15,579 with it. That is weak evidence: with zero events in 600 calls, the 95% Wilson
  upper bound is about 0.64%, so it cannot show the provider is reliable either way.
- 13 of the 14 malformed replies were repaired, and every repaired one was the Hebrew
  gershayim case. The 14th was not recovered and stayed unread.
- An earlier headline of "10.0% to 0.8% attrition" (12 of 120 vs 1 of 120 articles missing a
  complete set of readings) is not a failed-call rate. It is also confounded: a prompt
  rewrite and the enforced schema changed together (and a thinking-budget setting was sent
  but never confirmed to take effect). It must not be quoted as structured-output
  reliability.

One further caution from the same measurements: enforcement removes malformed JSON, not
self-contradictory JSON. A reply can be schema-valid and still say "refused" while also
giving a verdict. That is why the census has its own class for it, and why the judge's
parser rejects a reply carrying `"refused": true` as a schema violation instead of acting
on its verdict.
