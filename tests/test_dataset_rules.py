"""Rules every data file must keep: short quotations only, no personal data, clean labels."""

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest

from eval.dataset import load_pairs

DATA = Path(__file__).resolve().parent.parent / "eval" / "data"
REAL = DATA / "real_pairs.jsonl"
SYNTHETIC = DATA / "fixtures.jsonl"

MAX_CHARS = 200
MAX_SENTENCES = 3
PAYWALLED_HOSTS = {"haaretz.co.il", "themarker.com"}
LANGUAGES = {"he", "ar", "en"}

DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DAY_OR_MINUTE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?$")
HEX12 = re.compile(r"^[0-9a-f]{12}$")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)\+?\d[\d\s().-]{7,}\d(?!\d)")
SENTENCE_END = re.compile(r"[.!?؟]+(?=\s|$)")


def _sentences(text: str) -> int:
    return len(SENTENCE_END.findall(text.strip())) or 1


def _host(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host.removeprefix("www.")


def _raw_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _walk(node, path=""):
    """Yield (key, value) for every key in a nested JSON value."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item, path)


@pytest.fixture(scope="module")
def real():
    return load_pairs(REAL)


@pytest.fixture(scope="module")
def synthetic():
    return load_pairs(SYNTHETIC)


def _articles(pairs):
    return [art for p in pairs for art in (p.a, p.b)]


def test_real_set_size(real):
    assert len(real) == 10
    urls = {a.url for a in _articles(real)}
    assert None not in urls
    assert len(urls) == 15
    assert len({a.article_ref for a in _articles(real)}) == 15


def test_real_excerpts_are_short(real):
    for art in _articles(real):
        assert len(art.excerpt) <= MAX_CHARS, art.article_ref
        assert _sentences(art.excerpt) <= MAX_SENTENCES, art.article_ref


def test_real_urls_are_https_and_not_paywalled(real):
    for art in _articles(real):
        assert art.url.startswith("https://"), art.article_ref
        assert _host(art.url) not in PAYWALLED_HOSTS, art.article_ref
        assert not any(_host(art.url).endswith("." + h) for h in PAYWALLED_HOSTS)


def test_real_dates_and_refs(real):
    for art in _articles(real):
        assert DAY.match(art.published), art.article_ref
        assert HEX12.match(art.article_ref), art.article_ref
        assert art.outlet, art.article_ref


def test_no_contact_details_in_excerpts(real, synthetic):
    for art in _articles(real) + _articles(synthetic):
        assert not EMAIL.search(art.excerpt), art.article_ref
        assert not PHONE.search(art.excerpt), art.article_ref


def test_synthetic_rows_are_marked(synthetic):
    rows = _raw_rows(SYNTHETIC)
    assert rows and all(row["synthetic"] is True for row in rows)
    for art in _articles(synthetic):
        assert art.url is None or _host(art.url) == "example.invalid", art.article_ref
        assert art.article_ref.startswith("syn-")
        assert DAY_OR_MINUTE.match(art.published), art.article_ref
        assert len(art.excerpt) <= MAX_CHARS


def test_real_rows_are_not_marked_synthetic(real):
    assert not any(p.synthetic for p in real)


@pytest.mark.parametrize("path", [REAL, SYNTHETIC], ids=["real", "synthetic"])
def test_no_long_text_fields_anywhere(path):
    for row in _raw_rows(path):
        for key, value in _walk(row):
            if key in {"body", "text", "excerpt"} and isinstance(value, str):
                assert len(value) <= MAX_CHARS, (row["pair_id"], key)
            assert key not in {"body", "article_body", "html", "image", "thumbnail"}


@pytest.mark.parametrize("path", [REAL, SYNTHETIC], ids=["real", "synthetic"])
def test_labels_ids_and_languages(path):
    rows = _raw_rows(path)
    pairs = load_pairs(path)
    assert len({p.pair_id for p in pairs}) == len(pairs)
    for row in rows:
        assert isinstance(row["label_same_event"], bool)
    for p in pairs:
        assert p.a.language in LANGUAGES and p.b.language in LANGUAGES
        assert p.label_source


def test_synthetic_coverage(synthetic):
    assert len(synthetic) >= 18
    labels = {p.label_same_event for p in synthetic}
    assert labels == {True, False}
    assert all(p.notes for p in synthetic)
    # the v2 prompt reads publish times, so every synthetic article must carry a minute
    assert all("T" in a.published for a in _articles(synthetic))
