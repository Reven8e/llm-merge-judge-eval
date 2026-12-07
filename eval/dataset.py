"""Labeled pairs: loading and validation.

Each JSONL row holds two article excerpts and a gold label. Real rows carry a `date`
(day only); synthetic rows carry a `published` datetime. Both load into the same field.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

from judge.schema import Excerpt


class ArticleRecord(BaseModel):
    # forbid: a misspelled key in a data file should fail loudly, not be dropped
    model_config = ConfigDict(extra="forbid")

    article_ref: str
    outlet: str | None = None
    language: Literal["he", "ar", "en"]
    published: str | None = None
    url: str | None = None
    excerpt: str

    @model_validator(mode="before")
    @classmethod
    def _accept_date_alias(cls, data):
        if isinstance(data, dict) and "date" in data:
            if "published" in data:
                raise ValueError("use either 'date' or 'published', not both")
            data = {**data, "published": data["date"]}
            del data["date"]
        return data


class PairRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pair_id: str
    a: ArticleRecord
    b: ArticleRecord
    label_same_event: StrictBool
    lang_pair: str
    label_source: str
    synthetic: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _lang_pair_matches(self):
        expected = f"{self.a.language}-{self.b.language}"
        if self.lang_pair != expected:
            raise ValueError(f"{self.pair_id}: lang_pair {self.lang_pair!r} != {expected!r}")
        return self


def load_pairs(path: Path | str) -> list[PairRecord]:
    """Read and validate a JSONL file of pairs. Raises on the first bad row."""
    pairs: list[PairRecord] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                pairs.append(PairRecord.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return pairs


def _excerpt(rec: ArticleRecord) -> Excerpt:
    return Excerpt(
        text=rec.excerpt,
        outlet=rec.outlet,
        language=rec.language,
        published=rec.published,
        url=rec.url,
        ref=rec.article_ref,
    )


def to_excerpts(p: PairRecord) -> tuple[Excerpt, Excerpt]:
    return _excerpt(p.a), _excerpt(p.b)
