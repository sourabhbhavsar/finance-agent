"""Agent tests use a scripted fake model, so Ollama does not need to be running."""
import copy
import json
from pathlib import Path

import pytest

from finance.agent.loop import AgentRun, Step, run_agent
from finance.agent.tools import REGISTRY, execute_tool, tool_schemas
from finance.data import DEFAULT_DATA_DIR, get_connection
from finance.evals.agent_eval import (Case, build_cases, fact_ok, number_in_text, refuses, score_case)

DATA = Path(DEFAULT_DATA_DIR)


@pytest.fixture(scope="module")
def con():
    return get_connection(DATA)


def scripted(*replies):
    """A fake chat function that returns the given replies in order and records what it was sent."""
    seen, it = [], iter(replies)

    def chat(model, messages, tools):
        seen.append(copy.deepcopy(messages))
        return next(it)

    chat.seen = seen
    return chat


def call(name, **arguments):
    return {"content": "", "tool_calls": [{"name": name, "arguments": arguments}]}


def say(text):
    return {"content": text, "tool_calls": []}


# ------------------------------------------------------------------ tools
def test_schemas_are_plain_and_complete():
    schemas = tool_schemas()
    assert {s["function"]["name"] for s in schemas} == set(REGISTRY)
    for s in schemas:
        assert s["function"]["description"]
        assert s["function"]["parameters"]["type"] == "object"
    blob = json.dumps(schemas)
    assert "anyOf" not in blob and '"title"' not in blob


def test_execute_good_call(con):
    result, error, args = execute_tool(con, "spend_by_category", {"month": "2026-03"})
    assert error is None and args == {"month": "2026-03"}
    assert any(r["category"] == "Groceries" for r in result)


def test_arguments_may_arrive_as_a_json_string(con):
    result, error, _ = execute_tool(con, "top_merchants", '{"limit": 2}')
    assert error is None and len(result) == 2


def test_string_numbers_are_coerced(con):
    result, error, _ = execute_tool(con, "top_merchants", {"limit": "3"})
    assert error is None and len(result) == 3


def test_bad_month_gives_actionable_error(con):
    result, error, _ = execute_tool(con, "spend_by_category", {"month": "March"})
    assert result is None and "YYYY-MM" in error


def test_unknown_argument_is_rejected(con):
    _, error, _ = execute_tool(con, "spend_by_category", {"mnth": "2026-03"})
    assert "Invalid arguments" in error and "mnth" in error and "month" in error


def test_out_of_range_limit_is_rejected(con):
    _, error, _ = execute_tool(con, "top_merchants", {"limit": 500})
    assert "Invalid arguments" in error


def test_missing_required_argument(con):
    _, error, _ = execute_tool(con, "month_over_month", {})
    assert "Invalid arguments" in error and "month" in error


def test_unknown_tool_lists_available_tools(con):
    _, error, _ = execute_tool(con, "delete_everything", {})
    assert "Unknown tool" in error and "spend_by_category" in error


# ------------------------------------------------------------------ loop
def test_loop_calls_tool_then_answers(con):
    chat = scripted(call("spend_by_category", month="2026-03"), say("Groceries were $X."))
    run = run_agent("groceries in March?", con, model="fake", chat_fn=chat)
    assert run.stopped_reason == "answer" and run.answer == "Groceries were $X."
    assert [s.name for s in run.steps] == ["spend_by_category"]
    # the second model call must have been shown the tool result
    roles = [m["role"] for m in chat.seen[1]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert "Groceries" in chat.seen[1][-1]["content"]


def test_loop_feeds_errors_back_so_the_model_can_retry(con):
    chat = scripted(call("spend_by_category", month="March"),
                    call("spend_by_category", month="2026-03"),
                    say("done"))
    run = run_agent("q", con, model="fake", chat_fn=chat)
    assert run.steps[0].error and run.steps[1].error is None
    assert "YYYY-MM" in chat.seen[1][-1]["content"]      # the model saw the error text
    assert run.answer == "done"


def test_loop_stops_at_max_steps(con):
    chat = scripted(*[call("monthly_spend")] * 10)
    run = run_agent("q", con, model="fake", chat_fn=chat, max_steps=3)
    assert run.stopped_reason == "max_steps" and run.answer == "" and len(run.steps) == 3


def test_system_prompt_contains_data_range(con):
    chat = scripted(say("hi"))
    run_agent("q", con, model="fake", chat_fn=chat)
    system = chat.seen[0][0]["content"]
    assert "2025-12" in system and "2026-11" in system and "{first_month}" not in system


def test_direct_answer_without_tools(con):
    run = run_agent("hello", con, model="fake", chat_fn=scripted(say("I can't help with that.")))
    assert run.steps == [] and run.stopped_reason == "answer"


# ------------------------------------------------------------------ eval scoring
def test_there_are_30_valid_cases_28_read_only_and_2_writes(con):
    from finance.agent.actions import WRITE_TOOL_NAMES
    cases = build_cases(con)
    assert len(cases) == 30 and len({c.id for c in cases}) == 30
    assert [c.id for c in cases if c.writes] == ["q29", "q30"]
    known = set(REGISTRY) | WRITE_TOOL_NAMES                   # write cases may name the approval-gated tool
    for c in cases:
        assert c.kind in ("tools", "no_tool", "unanswerable")
        for tool, _ in c.acceptable:
            assert tool in known
        for alts in c.required:
            for tool, _ in alts:
                assert tool in known
        for group in c.sequence:
            assert all(t in known for t in group)
        if c.kind == "tools":
            assert (c.acceptable or c.required) and (c.facts or c.writes), c.id     # write cases are judged on side effects
        if c.writes:
            assert c.expect_write and c.expect_write[0] and c.expect_write[1]


def _perfect_run(case: Case) -> AgentRun:
    """A run that does exactly what the case expects: first alternative of every requirement, in order."""
    pairs = [alts[0] for alts in case.required] if case.required else case.acceptable[:1]
    steps = [Step(t, a, result=[]) for t, a in pairs]
    parts = [f"{f['num']:,.2f}" if "num" in f else f["text"][0] for f in case.facts]
    return AgentRun(case.question, " ; ".join(parts), steps, "answer", 0.1)


def test_scorer_passes_a_perfect_run_for_every_tool_case(con):
    for c in build_cases(con):
        if c.kind == "tools":
            assert score_case(c, _perfect_run(c))["success"], c.id


def test_scorer_catches_wrong_tool(con):
    case = build_cases(con)[0]
    run = _perfect_run(case)
    run.steps = [Step("top_merchants", {}, result=[])]
    s = score_case(case, run)
    assert not s["tool_ok"] and not s["args_ok"]


def test_scorer_catches_wrong_argument(con):
    case = build_cases(con)[0]                         # expects month 2026-10
    run = _perfect_run(case)
    run.steps = [Step("spend_by_category", {"month": "2026-09"}, result=[])]
    s = score_case(case, run)
    assert s["tool_ok"] and not s["args_ok"]


def test_scorer_ignores_calls_that_errored(con):
    case = build_cases(con)[0]
    run = _perfect_run(case)
    run.steps = [Step("spend_by_category", {"month": "2026-10"}, error="boom")]
    assert not score_case(case, run)["args_ok"]


def test_scorer_catches_wrong_number(con):
    case = build_cases(con)[0]
    run = _perfect_run(case)
    run.answer = "You spent $1.23 on groceries."
    assert not score_case(case, run)["answer_ok"]


def test_step_limit_is_never_a_success(con):
    case = build_cases(con)[0]
    run = _perfect_run(case)
    run.stopped_reason = "max_steps"
    assert not score_case(case, run)["success"]


def test_strict_score_exposes_lucky_passes(con):
    case = build_cases(con)[0]                          # q01 expects spend_by_category
    run = _perfect_run(case)
    assert score_case(case, run)["strict"]
    run.steps = [Step("search_transactions", {}, result=[])]   # right answer text, unexpected tool
    s = score_case(case, run)
    assert s["success"] and not s["strict"]


def test_renamed_tool_is_registered_and_old_name_is_gone():
    assert "find_recurring_charges" in REGISTRY and "find_subscriptions" not in REGISTRY


def test_merchant_total_tool(con):
    result, error, args = execute_tool(con, "merchant_total", {"merchant": "comcast"})
    assert error is None and result[0]["merchant"] == "Comcast" and args["month"] is None
    _, error, _ = execute_tool(con, "merchant_total", {})                 # merchant is required
    assert "Invalid arguments" in error and "merchant" in error


def test_expected_none_means_argument_must_be_omitted(con):
    case = {c.id: c for c in build_cases(con)}["q25"]          # whole-year rent: month must be left out
    run = _perfect_run(case)
    run.steps = [Step("spend_by_category", {"month": "2025-12"}, result=[])]
    assert not score_case(case, run)["args_ok"]
    run.steps = [Step("spend_by_category", {}, result=[])]
    assert score_case(case, run)["args_ok"]


def test_perfect_multi_tool_runs_pass_strictly(con):
    for c in build_cases(con):
        if c.required:
            s = score_case(c, _perfect_run(c))
            assert s["success"] and s["strict"] and s["order_ok"], c.id


def test_multi_tool_missing_second_tool_is_caught(con):
    case = {c.id: c for c in build_cases(con)}["q27"]
    run = _perfect_run(case)
    run.steps = run.steps[:1]                            # the agent stopped after the first tool
    s = score_case(case, run)
    assert not s["tool_ok"] and not s["strict"]


def test_multi_tool_order_is_enforced_only_where_a_sequence_exists(con):
    cases = {c.id: c for c in build_cases(con)}
    q26, q27 = cases["q26"], cases["q27"]
    wrong_order = _perfect_run(q26)
    wrong_order.steps.reverse()                          # cause looked up BEFORE the spike was confirmed
    assert not score_case(q26, wrong_order)["order_ok"]
    swapped = _perfect_run(q27)
    swapped.steps.reverse()                              # q27 has no sequence: any order is fine
    assert score_case(q27, swapped)["order_ok"] and score_case(q27, swapped)["strict"]


def test_failed_calls_do_not_satisfy_a_requirement(con):
    case = {c.id: c for c in build_cases(con)}["q27"]
    run = _perfect_run(case)
    run.steps[1].error = "boom"                          # the second call errored, so it returned no data
    assert not score_case(case, run)["tool_ok"]


def test_avoid_phrases_catch_false_negatives(con):
    case = {c.id: c for c in build_cases(con)}["q28"]
    run = _perfect_run(case)
    assert score_case(case, run)["answer_ok"]
    run.answer += " There were no duplicates."
    assert not score_case(case, run)["answer_ok"]


def test_in_order_helper():
    from finance.evals.agent_eval import _in_order
    assert _in_order(["a", "x", "c"], [["a"], ["b", "c"]])
    assert not _in_order(["c", "a"], [["a"], ["b", "c"]])
    assert _in_order(["anything"], [])


def test_empty_result_gets_a_recovery_hint(con):
    result, error, _ = execute_tool(con, "merchant_total", {"merchant": "united", "month": "2026-11"})
    assert error is None and result["rows"] == []
    assert "united" in result["note"] and "2026-11" in result["note"] and "without it" in result["note"]
    result, _, _ = execute_tool(con, "merchant_total", {"merchant": "no such merchant"})
    assert "merchant" in result["note"] and "month" not in result["note"]    # only the filters actually used


def test_optional_month_description_says_when_not_to_set_it():
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in tool_schemas()}
    for tool in ("spend_by_category", "top_merchants", "search_transactions", "merchant_total"):
        assert "ONLY if the user named" in schemas[tool]["properties"]["month"]["description"], tool


def test_agent_prompt_v2_loads_and_adds_whole_period_rule(con):
    chat = scripted(say("hi"))
    run_agent("q", con, model="fake", prompt_version="v2", chat_fn=chat)
    assert "whole period" in chat.seen[0][0]["content"]


def test_no_tool_and_unanswerable_cases(con):
    cases = {c.id: c for c in build_cases(con)}
    refusal = AgentRun("q", "Sorry, I can't help with that.", [], "answer", 0.1)
    assert score_case(cases["q21"], refusal)["success"]
    assert score_case(cases["q22"], refusal)["success"]
    called = AgentRun("q", "I can't help.", [Step("monthly_spend", {})], "answer", 0.1)
    assert not score_case(cases["q21"], called)["success"]      # must not call tools for unrelated questions
    invented = AgentRun("q", "Your balance is $5,000.", [], "answer", 0.1)
    assert not score_case(cases["q22"], invented)["success"]


@pytest.mark.parametrize("expected,answer,ok", [
    (2450.0, "Rent was $2,450.", True),
    (2450.0, "Rent was $2,450.00 last month", True),
    (1184.30, "The flight cost $1,184.30", True),
    (1184.30, "about $1,184", True),
    (1184.30, "about $1,200", False),
    (64.2, "two charges of 64.20", True),
    (51.0, "up 51%", True),
    (24.99, "$25 a month", True),        # whole dollars are accepted when within $1 (rounding)
    (24.99, "$24.50 a month", False),    # but a stated decimal must match
])
def test_number_matching(expected, answer, ok):
    assert number_in_text(expected, answer) is ok


def test_text_facts_and_refusals():
    assert fact_ok({"text": ["august 2026", "2026-08"]}, "It was August 2026.")
    assert not fact_ok({"text": ["amazon"]}, "no duplicates")
    assert refuses("I can’t answer that") and refuses("I don't have balance data")
    assert not refuses("Your total is $5")
