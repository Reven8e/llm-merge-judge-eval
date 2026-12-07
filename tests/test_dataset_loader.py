import json

import pytest
from pydantic import ValidationError

from eval.dataset import PairRecord, load_pairs, to_excerpts
from judge.schema import Excerpt


def _row(**over):
    row = {
        "pair_id": "t-1",
        "a": {"article_ref": "r1", "outlet": "X", "language": "he", "date": "2026-01-02",
              "url": "https://example.invalid/a", "excerpt": "שלום"},
        "b": {"article_ref": "r2", "outlet": "Y", "language": "en", "published": "2026-01-02T10:30",
              "url": None, "excerpt": "Hello"},
        "label_same_event": False,
        "lang_pair": "he-en",
        "label_source": "test",
    }
    row.update(over)
    return row


def _write(tmp_path, *rows):
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def test_date_and_published_both_load_into_published(tmp_path):
    (pair,) = load_pairs(_write(tmp_path, _row()))
    assert pair.a.published == "2026-01-02"
    assert pair.b.published == "2026-01-02T10:30"
    assert pair.synthetic is False and pair.notes is None


def test_to_excerpts_maps_fields(tmp_path):
    (pair,) = load_pairs(_write(tmp_path, _row()))
    a, b = to_excerpts(pair)
    assert isinstance(a, Excerpt) and isinstance(b, Excerpt)
    assert (a.text, a.outlet, a.language, a.published, a.url, a.ref) == (
        "שלום", "X", "he", "2026-01-02", "https://example.invalid/a", "r1")
    assert (b.text, b.language, b.published, b.url) == ("Hello", "en", "2026-01-02T10:30", None)


def test_blank_lines_are_skipped_and_str_path_works(tmp_path):
    path = _write(tmp_path, _row(), _row(pair_id="t-2"))
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert [p.pair_id for p in load_pairs(str(path))] == ["t-1", "t-2"]


def test_label_must_be_a_real_bool(tmp_path):
    with pytest.raises(ValueError, match="pairs.jsonl:1"):
        load_pairs(_write(tmp_path, _row(label_same_event="false")))


def test_unknown_language_is_rejected(tmp_path):
    row = _row()
    row["a"]["language"] = "fr"
    row["lang_pair"] = "fr-en"
    with pytest.raises(ValueError):
        load_pairs(_write(tmp_path, row))


def test_lang_pair_must_match_languages(tmp_path):
    with pytest.raises(ValueError, match="lang_pair"):
        load_pairs(_write(tmp_path, _row(lang_pair="he-he")))


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_pairs(_write(tmp_path, _row(lable_same_event=True)))


def test_date_and_published_together_are_rejected():
    row = _row()
    row["a"]["published"] = "2026-01-02"
    with pytest.raises(ValidationError):
        PairRecord.model_validate(row)


def test_error_names_the_line(tmp_path):
    bad = _row()
    del bad["label_source"]
    with pytest.raises(ValueError, match=r"pairs.jsonl:2"):
        load_pairs(_write(tmp_path, _row(), bad))
