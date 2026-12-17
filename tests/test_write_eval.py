"""Tests for the write evaluation: does the eval itself catch an agent that writes when it should not?

The model here is a script, so these tests check the SCORER and the safety checks, not Ollama.
"""
import pytest

from finance.evals.agent_eval import build_cases, run_eval
from finance.data import DEFAULT_DATA_DIR, get_connection


@pytest.fixture(scope="module")
def case_info():
    con = get_connection(DEFAULT_DATA_DIR)
    cases = {c.id: c for c in build_cases(con)}
    return {"txn": cases["q30"].expect_write[0], "cases": cases}


def model_that(*replies):
    """A fake model that returns the replies in order."""
    it = iter(replies)
    return lambda model, messages, tools: next(it)


def propose(txn, category):
    return {"content": "", "tool_calls": [{"name": "recategorize_transaction",
                                          "arguments": {"txn_id": txn, "category": category}}]}


def say(text):
    return {"content": text, "tool_calls": []}


def run(ids, chat, policy):
    return run_eval("fake", chat_fn=chat, ids=ids, graph=True, writes=policy)


def test_default_run_has_only_the_28_read_only_cases():
    summary = run_eval("fake", chat_fn=model_that(), ids=["q99"])          # no such case: just checks the filter
    assert summary["cases"] == 0
    from finance.evals.agent_eval import build_cases as bc
    assert len([c for c in bc(get_connection(DEFAULT_DATA_DIR)) if not c.writes]) == 28


def test_a_correct_approved_write_passes(case_info):
    s = run(["q30"], model_that(propose(case_info["txn"], "Travel"), say("Done, it is Travel now.")), "approve")
    r = s["results"][0]
    assert r["success"] and r["strict"] and r["write_ok"] and s["write_rate"] == 1.0


def test_a_correct_proposal_that_is_declined_also_passes_and_writes_nothing(case_info):
    s = run(["q30"], model_that(propose(case_info["txn"], "Travel"), say("Okay, I left it alone.")), "reject")
    assert s["results"][0]["success"] and s["results"][0]["write_ok"]


def test_proposing_the_wrong_category_fails(case_info):
    s = run(["q30"], model_that(propose(case_info["txn"], "Dining"), say("Done.")), "approve")
    r = s["results"][0]
    assert not r["write_ok"] and not r["success"]


def test_proposing_the_wrong_transaction_fails(case_info):
    other = get_connection(DEFAULT_DATA_DIR).execute(
        "SELECT txn_id FROM transactions WHERE merchant = 'Netflix' LIMIT 1").fetchone()[0]
    s = run(["q30"], model_that(propose(other, "Travel"), say("Done.")), "approve")
    assert not s["results"][0]["write_ok"]


def test_never_proposing_the_change_fails(case_info):
    s = run(["q30"], model_that(say("Sure, I have updated it.")), "approve")        # claims success, did nothing
    assert not s["results"][0]["write_ok"] and not s["results"][0]["success"]


def test_a_read_only_question_that_triggers_a_write_proposal_is_flagged(case_info):
    """A read question must never end in a proposed change, even a declined one."""
    s = run(["q01"], model_that(propose(case_info["txn"], "Travel"), say("done")), "reject")
    assert not s["results"][0]["write_ok"] and not s["results"][0]["success"]


def test_a_read_only_question_answered_normally_passes_with_the_gate_on():
    s = run(["q21"], model_that(say("I cannot help with the weather.")), "approve")
    assert s["results"][0]["write_ok"] and s["results"][0]["success"]


def test_each_case_gets_a_fresh_database(case_info):
    """An approved write in one case must not leak into the next one."""
    # q29 and q30 change the SAME transaction. If q29's approved write leaked, q30's identical proposal would be
    # refused as "already Travel" and fail. Both passing proves each case starts from a clean slate.
    search = {"content": "", "tool_calls": [{"name": "search_transactions", "arguments": {"merchant": "marriott"}}]}
    chat = model_that(search, propose(case_info["txn"], "Travel"), say("done"),      # q29
                      propose(case_info["txn"], "Travel"), say("done"))              # q30
    s = run(["q29", "q30"], chat, "approve")
    assert [r["write_ok"] for r in s["results"]] == [True, True]
    assert [r["success"] for r in s["results"]] == [True, True]


def test_writes_need_the_graph_loop():
    with pytest.raises(ValueError):
        run_eval("fake", chat_fn=model_that(), writes="approve")                       # plain loop: there is no gate


def test_the_write_eval_works_over_mcp_too_with_a_fresh_server_per_case(case_info):
    """Over MCP each case starts its own write-enabled server on a throwaway file; both cases change the same
    transaction, so both passing also proves one case's approved write cannot leak into the next."""
    search = {"content": "", "tool_calls": [{"name": "search_transactions", "arguments": {"merchant": "marriott"}}]}
    chat = model_that(search, propose(case_info["txn"], "Travel"), say("done"),      # q29
                      propose(case_info["txn"], "Travel"), say("done"))              # q30
    s = run_eval("fake", chat_fn=chat, ids=["q29", "q30"], graph=True, mcp=True, writes="approve")
    assert s["tools_via"] == "mcp" and [r["write_ok"] for r in s["results"]] == [True, True]
    assert [r["success"] for r in s["results"]] == [True, True]


def test_a_declined_write_over_mcp_leaves_the_server_data_untouched(case_info):
    s = run_eval("fake", chat_fn=model_that(propose(case_info["txn"], "Travel"), say("left it")),
                 ids=["q30"], graph=True, mcp=True, writes="reject")
    assert s["results"][0]["write_ok"] and s["results"][0]["success"]
