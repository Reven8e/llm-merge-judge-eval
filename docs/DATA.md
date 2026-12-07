# Data

Two small JSONL files live in `eval/data/`. Both use the same row shape, and
`eval/dataset.py` validates them on load.

| File | Rows | What it is |
|---|---|---|
| `real_pairs.jsonl` | 10 pairs | Short excerpts from published news articles, with a same-event label. |
| `fixtures.jsonl` | 20 pairs | Invented excerpts written for this repository, with a label and a note on the case. |

## Row shape

```json
{"pair_id": "...", "a": {...}, "b": {...}, "label_same_event": true,
 "lang_pair": "he-ar", "label_source": "...", "synthetic": true, "notes": "..."}
```

Each side (`a`, `b`) has `article_ref`, `outlet`, `language` (`he`, `ar` or `en`),
a day (`date`) or a minute-precision time (`published`), `url`, and `excerpt`.
`synthetic` and `notes` appear only in the synthetic file. The loader maps both
`date` and `published` onto one `published` field.

## real_pairs.jsonl

- 10 pairs built from 15 distinct real articles from named outlets. Languages are
  Hebrew and Arabic.
- Each `excerpt` is a leading fragment of the article (a clause or a sentence,
  possibly clipped), contiguous and copied verbatim, at most 200 characters and 3
  sentences. It is shown with the outlet, the URL and the day, so a reader can open
  the article and check it.
- The excerpts remain the property of their publishers. They are included only as
  short quotations for evaluating a classifier, not to substitute for the articles.
- Arabic excerpts are shown in the original, with no translation.
- No article bodies, no images, and no outlets behind a paid subscription.
- The `date` comes from the page's own metadata and was not verified. Only the day
  is known, so the time rules in the v2 prompt (for example "12 hours later") cannot
  be exercised on this file.
- The labels come from a hand-labelled set written in June 2026. Who labelled it
  is not recorded. Read each label as the author's reading, not as a statement by
  any outlet.
- The set is tiny: 10 pairs, of which 2 are same-event. Any accuracy figure on it
  has a very wide confidence interval (see the Wilson intervals in the results), so
  treat it as a smoke test, not a benchmark.

## fixtures.jsonl

- 20 synthetic pairs, `synthetic: true` on every row, `url` always `null`, outlets
  such as "Example Daily". Towns, people and organisations are invented, and no
  event in the file happened.
- Every article has a `published` time to the minute, because the v2 prompt reads
  publish times. The times are chosen to fit each case (for example 2h15 apart for a
  refreshed figure, about 23 hours apart for a next-day figure).
- 8 same-development pairs and 12 different-development pairs. Language pairs:
  he-he 6, ar-ar 3, en-en 3, he-ar 3, he-en 2, ar-en 1, en-he 1, ar-he 1.
- The cases covered, each with an English note in the `notes` field:
  1. Same incident, different wording.
  2. Same incident, copy in another language.
  3. Follow-up of the same incident with new details (same).
  4. Commentary on the same development (same).
  5. A figure refreshed within about three hours (same).
  6. A figure refreshed the next day (different).
  7. A statement about a measure versus the measure being enacted (different).
  8. Two separate incidents of the same kind in the same area (different).
  9. Same larger event, different development, such as a speech versus a curfew (different).
  10. Same people and place, unrelated news (different).
  11. A final result or reversal that changes the story (different).
- The fixtures are written to probe the prompt's rules, so scores on them say
  little about performance on real news. They are not a held-out test set.

## Language and time zone

The prompts in `judge/prompts/` are used unchanged: they say "Hebrew/Arabic" and read
publish times as "Israel time". The English fixtures (he-en, ar-en, en-en, en-he) are
therefore out of distribution for that wording, and their times are written as if they
were Israel time. Read scores on those rows as a stress test of the prompt, not as
evidence that it suits English.

`lang_pair` must equal `"<a.language>-<b.language>"`, so order matters (`ar-he` and
`he-ar` are different values), and unknown keys in a row are rejected on load.

## Checks

`tests/test_dataset_rules.py` enforces the limits above on every run: excerpt length
and sentence count, https URLs, no paid-subscription hosts, date format, reference
format, no email or phone patterns, boolean labels, and the synthetic markers.

## Removal requests

If you are a publisher or author and want an excerpt removed, open an issue in this
repository. The excerpt will be removed on request.

## License

The MIT license covers the code, the prompts and the synthetic data only. It does not
cover the excerpts in `real_pairs.jsonl`.
