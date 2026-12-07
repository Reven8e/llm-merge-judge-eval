import pytest
from fakes import ScriptedCaller, ex

from judge.judge import MergeJudge
from judge.prompts import build_input

A = ex("first excerpt", "he", ref="aaa", published="2026-06-08")
B = ex("second excerpt", "he", ref="bbb", published="2026-06-08")


def judge(script, version="v2_who", **kw):
    caller = ScriptedCaller(script=script)
    return MergeJudge(caller, version=version, **kw), caller


def test_v1_is_one_call_with_the_v1_prompt():
    j, caller = judge([(True, 0.9)], "v1")
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.calls) == (True, "single_call_same", 1)
    assert caller.calls == [("v1", build_input("v1", A, B))]
    j, _ = judge([(False, 0.9)], "v1")
    assert j.decide(A, B).reason == "single_call_different"


def test_v2_asks_both_orders_with_the_same_prompt():
    j, caller = judge([(True, 0.9), (True, 0.7)], "v2")
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.calls, d.confidence) == (True, "same_both_orders", 2, 0.7)
    assert caller.calls == [("v2", build_input("v2", A, B)), ("v2", build_input("v2", B, A))]
    assert [(o.order, o.prompt_version) for o in d.orders] == [("AB", "v2"), ("BA", "v2")]


def test_v2_who_uses_the_who_prompt_only_for_the_reversed_order():
    j, caller = judge([(True, 0.9), (True, 0.9)])
    d = j.decide(A, B)
    assert caller.versions == ["v2", "v2_who"]
    assert caller.calls[1][1] == build_input("v2_who", B, A)  # swapped excerpts
    assert [(o.order, o.prompt_version) for o in d.orders] == [("AB", "v2"), ("BA", "v2_who")]
    assert (d.version, d.model) == ("v2_who", "scripted-model")


def test_early_exit_skips_the_second_call_when_the_first_says_different():
    j, caller = judge([(False, 0.8)])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.calls, d.abstained) == (False, "different_ab", 1, False)
    assert len(caller.calls) == 1 and len(d.orders) == 1


def test_without_early_exit_both_calls_are_made_and_reason_stays_different_ab():
    j, caller = judge([(False, 0.8), (True, 0.9)], "v2", early_exit=False)
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.calls) == (False, "different_ab", 2)
    assert len(caller.calls) == 2


def test_second_order_disagreeing_blocks_the_merge():
    j, _ = judge([(True, 0.9), (False, 0.8)])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.calls, d.confidence) == (False, "different_ba", 2, 0.8)


def test_cross_language_floor_downgrades_a_low_confidence_same():
    ar = ex("arabic excerpt", "ar", ref="ccc")
    j, _ = judge([(True, 0.9), (True, 0.59)])
    d = j.decide(A, ar)
    assert (d.merge, d.reason, d.abstained, d.confidence) == (
        False, "low_confidence_cross_lang", True, 0.59)
    assert d.calls == 2


def test_cross_language_floor_uses_the_lower_confidence_and_is_inclusive():
    ar = ex("arabic excerpt", "ar")
    j, _ = judge([(True, 0.5), (True, 0.95)])
    assert j.decide(A, ar).reason == "low_confidence_cross_lang"
    j, _ = judge([(True, 0.6), (True, 0.95)])
    assert j.decide(A, ar).merge is True


def test_same_language_floor_is_not_applied():
    j, _ = judge([(True, 0.1), (True, 0.2)])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.confidence) == (True, "same_both_orders", False, 0.1)


def test_cross_language_different_is_not_an_abstention():
    ar = ex("arabic excerpt", "ar")
    j, _ = judge([(False, 0.1)])
    d = j.decide(A, ar)
    assert (d.reason, d.abstained) == ("different_ab", False)


@pytest.mark.parametrize("version,n", [("v1", 1), ("v2", 2), ("v2_who", 2)])
def test_a_merge_needs_every_call_to_say_same(version, n):
    j, caller = judge([(True, 0.9)] * n, version)
    assert j.decide(A, B).merge is True and len(caller.calls) == n


def test_v1_cross_language_same_obeys_the_floor_like_the_other_versions():
    ar = ex("arabic excerpt", "ar")
    j, _ = judge([(True, 0.45)], "v1")
    d = j.decide(A, ar)
    assert (d.merge, d.reason, d.abstained, d.calls) == (
        False, "low_confidence_cross_lang", True, 1)
    j, _ = judge([(True, 0.6)], "v1")
    assert j.decide(A, ar).reason == "single_call_same"
    j, _ = judge([(True, 0.1)], "v1")
    assert j.decide(A, B).merge is True  # same language: no floor


def test_an_explicit_different_survives_a_failed_second_call_without_early_exit():
    j, caller = judge([(False, 0.8), (None, None)], "v2", early_exit=False)
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.calls) == (False, "different_ab", False, 2)
    assert len(caller.calls) == 2


def test_a_failed_first_call_still_abstains_and_skips_the_second():
    j, caller = judge([(None, None), (False, 0.9)], "v2", early_exit=False)
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, len(caller.calls)) == (False, "unparseable", True, 1)
    # a same first order followed by a failure is not a "different": it abstains
    j, _ = judge([(True, 0.9), (None, None)], "v2", early_exit=False)
    assert j.decide(A, B).abstained is True


def test_setup_errors_are_not_hidden_as_abstentions():
    from judge.callers import SetupError

    j, _ = judge([SetupError("no tool support")])
    with pytest.raises(SetupError):
        j.decide(A, B)
