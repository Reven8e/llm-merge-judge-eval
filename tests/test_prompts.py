import hashlib

import pytest
from fakes import ex

from judge.prompts import (
    KEY,
    PROMPT_FILES,
    PROMPTS_DIR,
    SCHEMA_FOR,
    build_input,
    load_prompt,
    prompt_md5,
)
from judge.schema import JudgeVerdict, LegacyVerdict, WhoVerdict

PINS = {
    "v1": "dac269e1297cb4f0dd5a761b1a5a4533",
    "v2": "9a652f73bfd8588812e40181b431dee2",
    "v2_who": "2eb4917552a8fcbbf3dfe60fb9556af1",
}


@pytest.mark.parametrize("version", PINS)
def test_prompt_md5_is_pinned(version):
    assert prompt_md5(version) == PINS[version]


@pytest.mark.parametrize("version", PINS)
def test_prompt_is_read_byte_exact(version):
    raw = (PROMPTS_DIR / PROMPT_FILES[version]).read_bytes()
    assert load_prompt(version).encode("utf-8") == raw
    assert hashlib.md5(raw).hexdigest() == PINS[version]


def test_keys_and_schemas():
    assert KEY == {"v1": "same_event", "v2": "same_development", "v2_who": "same_development"}
    assert SCHEMA_FOR == {"v1": LegacyVerdict, "v2": JudgeVerdict, "v2_who": WhoVerdict}
    assert "same_development" in load_prompt("v2_who") and '"a"' in load_prompt("v2_who")


def test_v1_input_is_text_only_even_with_dates():
    a = ex("alpha", published="2026-06-08")
    b = ex("beta", published="2026-06-09T10:00")
    assert build_input("v1", a, b) == f"{load_prompt('v1')}\n\nA:\nalpha\n\nB:\nbeta"


def test_v2_labels_date_only_stays_date_only():
    a = ex("alpha", published="2026-06-08")
    b = ex("beta", published="2026-06-09")
    assert build_input("v2", a, b) == (
        f"{load_prompt('v2')}\n\nA:\n[2026-06-08]\nalpha\n\nB:\n[2026-06-09]\nbeta"
    )


def test_v2_who_datetime_renders_minutes_with_a_space():
    a = ex("alpha", published="2026-06-08T21:35")
    b = ex("beta", published="2026-06-08T21:35:59")
    text = build_input("v2_who", a, b)
    assert text.startswith(load_prompt("v2_who"))
    assert "A:\n[2026-06-08 21:35]\nalpha" in text and "B:\n[2026-06-08 21:35]\nbeta" in text


def test_v2_without_publish_time_has_no_label():
    assert build_input("v2", ex("alpha"), ex("beta")).endswith("A:\nalpha\n\nB:\nbeta")


def test_one_side_labelled_only():
    text = build_input("v2", ex("alpha", published="2026-06-08"), ex("beta"))
    assert text.endswith("A:\n[2026-06-08]\nalpha\n\nB:\nbeta")
