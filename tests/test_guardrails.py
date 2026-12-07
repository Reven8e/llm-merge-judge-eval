import json

import pytest
from fakes import FakeToolChatModel, ScriptedCaller, ex, outcome

from judge.callers import MissingCacheEntry, PromptJsonCaller
from judge.judge import AuditLog, CallBudget, Guardrails, MergeJudge
from judge.prompts import prompt_md5

A = ex("first", "he", ref="aaa")
B = ex("second", "he", ref="bbb")


def make(script, **kw):
    caller = ScriptedCaller(script=script)
    return MergeJudge(caller, **kw), caller


@pytest.mark.parametrize("served", [{"served_a": True}, {"served_b": True},
                                    {"served_a": True, "served_b": True}])
def test_served_stories_are_never_merged_and_cost_no_calls(served):
    j, caller = make([(True, 1.0), (True, 1.0)])
    d = j.decide(A, B, **served)
    assert (d.merge, d.reason, d.calls, d.orders, d.abstained) == (
        False, "blocked_served", 0, [], False)
    assert caller.calls == []


def test_size_cap_boundary():
    g = Guardrails(max_story_size=5)
    j, caller = make([(True, 1.0)] * 4, guardrails=g)
    assert j.decide(A, B, story_size=5).merge is True
    d = j.decide(A, B, story_size=6)
    assert (d.merge, d.reason, d.calls) == (False, "size_cap", 0)
    assert len(caller.calls) == 2  # only the first decision called the model


def test_default_cap_is_35():
    j, _ = make([])
    assert j.decide(A, B, story_size=36).reason == "size_cap"


def test_guards_run_before_budget_and_model():
    j, caller = make([], budget=CallBudget(0))
    assert j.decide(A, B, served_a=True).reason == "blocked_served"
    assert j.decide(A, B, story_size=99).reason == "size_cap"
    assert caller.calls == []


def test_budget_unit():
    b = CallBudget(2)
    assert (b.remaining, b.spend(), b.spend(), b.spend(), b.remaining) == (2, True, True, False, 0)
    assert CallBudget(3).spend(4) is False


def test_budget_exhaustion_mid_decision_fails_closed():
    j, caller = make([(True, 0.9), (True, 0.9)], budget=CallBudget(1))
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.calls) == (False, "budget_exhausted", True, 1)
    assert len(caller.calls) == 1 and len(d.orders) == 1
    assert j.audit.records[-1]["reason"] == "budget_exhausted"


def test_budget_is_shared_across_decisions_and_early_exit_saves_it():
    j, caller = make([(False, 0.9), (True, 0.9), (True, 0.9)], budget=CallBudget(3))
    assert j.decide(A, B).reason == "different_ab"  # 1 call
    assert j.decide(A, B).merge is True  # 2 calls, budget now 0
    d = j.decide(A, B)
    assert (d.reason, d.calls) == ("budget_exhausted", 0)
    assert len(caller.calls) == 3


def test_default_budget_comes_from_the_guardrails():
    j, caller = make([(True, 0.9)] * 4, guardrails=Guardrails(max_calls=3))
    assert j.decide(A, B).merge is True
    assert j.decide(A, B).reason == "budget_exhausted"
    assert len(caller.calls) == 3


@pytest.mark.parametrize(
    "bad,reason",
    [
        (outcome(None, None, error="unparseable"), "unparseable"),
        (outcome(None, None, error="schema_violation"), "unparseable"),
        (outcome(None, None, error="provider_error"), "provider_error"),
    ],
)
def test_a_failed_call_fails_closed_in_either_order(bad, reason):
    j, caller = make([bad])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.calls) == (False, reason, True, 1)
    j, caller = make([(True, 0.9), bad])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.calls) == (False, reason, True, 2)


def test_raising_caller_never_escapes_the_judge():
    j, _ = make([RuntimeError("socket closed")])
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained) == (False, "provider_error", True)
    assert "socket closed" in d.orders[0].outcome.raw


def test_missing_replay_entry_is_not_swallowed():
    j, _ = make([MissingCacheEntry("x")])
    with pytest.raises(MissingCacheEntry):
        j.decide(A, B)


def test_real_transport_garbage_reply_fails_closed():
    llm = FakeToolChatModel(script=["Both articles discuss the same thing, I think."])
    j = MergeJudge(PromptJsonCaller(llm, "fake"))
    d = j.decide(A, B)
    assert (d.merge, d.reason, d.abstained, d.calls) == (False, "unparseable", True, 1)
    assert d.model == "fake"


def test_real_transport_string_false_does_not_merge():
    reply = '{"same_development": "false", "confidence": 0.99}'
    j = MergeJudge(PromptJsonCaller(FakeToolChatModel(script=[reply]), "fake"))
    d = j.decide(A, B)
    assert d.merge is False and d.abstained is True


def test_audit_gets_one_record_per_decision_including_blocked_ones():
    j, _ = make([(True, 0.9), (True, 0.8), (False, 0.7)])
    j.decide(A, B)
    j.decide(A, B, served_b=True)
    j.decide(A, B, story_size=100)
    j.decide(A, B)
    assert [r["reason"] for r in j.audit.records] == [
        "same_both_orders", "blocked_served", "size_cap", "different_ab"]
    assert len(j.audit) == 4


def test_audit_record_explains_the_merge():
    audit = AuditLog()
    j, _ = make([outcome(True, 0.9, raw="reply-ab"), outcome(True, 0.8, raw="reply-ba")],
                audit=audit)
    j.decide(A, B, story_size=3)
    (rec,) = audit.records
    assert (rec["a_ref"], rec["b_ref"], rec["version"], rec["model"]) == (
        "aaa", "bbb", "v2_who", "scripted-model")
    assert rec["prompt_md5"] == {"v2": prompt_md5("v2"), "v2_who": prompt_md5("v2_who")}
    assert [o["reply"] for o in rec["orders"]] == ["reply-ab", "reply-ba"]
    assert [o["prompt_version"] for o in rec["orders"]] == ["v2", "v2_who"]
    assert (rec["merge"], rec["reason"], rec["story_size"], rec["cross_lang"]) == (
        True, "same_both_orders", 3, False)
    assert not any("time" in k or k == "ts" for k in rec)


def test_audit_of_a_guard_decision_has_no_orders_or_prompts():
    j, _ = make([])
    j.decide(A, B, served_a=True)
    rec = j.audit.records[0]
    assert (rec["orders"], rec["prompt_md5"], rec["merge"], rec["served_a"]) == (
        [], {}, False, True)


def test_audit_jsonl_is_append_only_and_deterministic(tmp_path):
    def run(path):
        j, _ = make([(True, 0.9), (True, 0.8), (False, 0.7)], audit=AuditLog(path))
        j.decide(A, B)
        j.decide(A, B)
        j.decide(A, B, served_a=True)
        return path.read_text(encoding="utf-8")

    first, second = run(tmp_path / "one.jsonl"), run(tmp_path / "two.jsonl")
    assert first == second
    lines = [json.loads(line) for line in first.splitlines()]
    assert [r["reason"] for r in lines] == ["same_both_orders", "different_ab", "blocked_served"]
    path = tmp_path / "one.jsonl"
    j, _ = make([(True, 0.9)], audit=AuditLog(path))
    j.decide(A, B, served_a=True)  # a new log object appends, never truncates
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4


def test_guardrails_are_frozen():
    with pytest.raises(AttributeError):
        Guardrails().max_calls = 1  # type: ignore[misc]
