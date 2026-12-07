import pytest
from pydantic import ValidationError

from judge.schema import (
    ABSTAIN_REASONS,
    CallOutcome,
    Excerpt,
    JudgeVerdict,
    LegacyVerdict,
    WhoVerdict,
)


def test_verdict_rejects_string_booleans():
    with pytest.raises(ValidationError):
        JudgeVerdict(same_development="false", confidence=0.5)
    with pytest.raises(ValidationError):
        JudgeVerdict(same_development=0, confidence=0.5)
    assert JudgeVerdict(same_development=False, confidence=0.5).same_development is False


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_verdict_confidence_must_be_a_probability(conf):
    with pytest.raises(ValidationError):
        JudgeVerdict(same_development=True, confidence=conf)


def test_who_verdict_needs_both_actor_lines():
    with pytest.raises(ValidationError):
        WhoVerdict(same_development=True, confidence=0.9, a="x: y")
    ok = WhoVerdict(same_development=True, confidence=0.9, a="x: y", b="z: w")
    assert ok.a == "x: y" and ok.b == "z: w"


def test_legacy_verdict_uses_the_old_key():
    assert LegacyVerdict(same_event=True, confidence=1).same_event is True
    with pytest.raises(ValidationError):
        LegacyVerdict(same_development=True, confidence=1)


def test_excerpt_language_is_closed_set():
    assert Excerpt(text="t", language="ar").published is None
    with pytest.raises(ValidationError):
        Excerpt(text="t", language="fr")


def test_call_outcome_defaults():
    out = CallOutcome(raw="r", same=None, confidence=None, error="unparseable")
    assert out.repaired is False and out.latency_s is None
    with pytest.raises(ValidationError):
        CallOutcome(raw="r", same=None, confidence=None, error="boom")


def test_abstain_reasons_are_exactly_the_fail_closed_ones():
    assert ABSTAIN_REASONS == {
        "unparseable",
        "provider_error",
        "budget_exhausted",
        "low_confidence_cross_lang",
    }
