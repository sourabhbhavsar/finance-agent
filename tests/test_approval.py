"""Milestone 8 tests: the approval gate, with in-process tools (LocalTools). The same behavior over MCP is tested in
test_mcp_writes.py. Every test uses a temporary categories file, never your real one."""
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from finance.agent.actions import PREVIEW_TOOL, WRITE_TOOL, WriteActions
from finance.agent.graph import resume_agent_graph, run_agent_graph
from finance.agent.loop import run_agent
from finance.agent.sources import LocalTools
from finance.agent.tools import REGISTRY, TOOLS
from finance.data import DEFAULT_DATA_DIR, get_connection
from finance.store import load_categories


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}


def calls(*pairs):
    return {"content": "", "tool_calls": [{"name": n, "arguments": a} for n, a in pairs]}


def say(text):
    return {"content": text, "tool_calls": []}


def scripted(*replies):
    """A fake model: returns the replies in order and records the messages and tool names it was shown."""
    it = iter(replies)

    def chat(model, messages, tools):
        chat.seen.append([dict(m) for m in messages])
        chat.tool_names.append([t["function"]["name"] for t in tools])
        return next(it)
    chat.seen, chat.tool_names = [], []
    return chat


@pytest.fixture
def env(tmp_path):
    """A fresh connection, a temp categories file, a write-enabled tool source, and a Marriott txn id
    (in rules-only mode its category is 'Uncategorized', so moving it to Travel is a real change)."""
    con = get_connection(DEFAULT_DATA_DIR)
    db = tmp_path / "cats.sqlite"
    writes = WriteActions(con, db)
    txn = con.execute("SELECT txn_id FROM transactions WHERE merchant = 'Marriott' LIMIT 1").fetchone()[0]
    return {"con": con, "db": db, "writes": writes, "tools": LocalTools(con, writes=writes), "txn": txn}


def category_of(con, txn_id):
    return con.execute("SELECT category FROM transactions WHERE txn_id = ?", [txn_id]).fetchone()[0]


def approve_all(proposals):
    return [True] * len(proposals)


def reject_all(proposals):
    return [False] * len(proposals)


def args(env, category="Travel", txn=None):
    return {"txn_id": txn or env["txn"], "category": category}


# ------------------------------------------------------------------ the preview and the write, directly
def test_preview_describes_the_real_effect_and_changes_nothing(env):
    proposal, error = env["writes"].call(PREVIEW_TOOL, args(env, "travel"))
    assert error is None
    assert proposal["merchant"] == "Marriott" and proposal["new_category"] == "Travel"       # case-insensitive match
    assert proposal["current_category"] == "Uncategorized"
    assert proposal["affects_transactions"] >= 1                                              # the REAL scope is shown
    assert not env["db"].exists() and category_of(env["con"], env["txn"]) == "Uncategorized"


def test_affected_count_covers_every_transaction_with_the_same_description(env):
    amazon = env["con"].execute("SELECT txn_id, raw_description FROM transactions WHERE merchant = 'Amazon' LIMIT 1").fetchone()
    same = env["con"].execute("SELECT COUNT(*) FROM transactions WHERE raw_description = ?", [amazon[1]]).fetchone()[0]
    proposal, _ = env["writes"].call(PREVIEW_TOOL, {"txn_id": amazon[0], "category": "Dining"})
    assert proposal["affects_transactions"] == same


@pytest.mark.parametrize("tool", [PREVIEW_TOOL, WRITE_TOOL])
@pytest.mark.parametrize("bad, fragment", [
    ({"txn_id": "NOPE999", "category": "Travel"}, "No transaction"),
    ({"txn_id": "X", "category": "Spaceships"}, "Allowed:"),
    ({"txn_id": "X"}, "category"),
    ({"txn_id": "X", "category": "Travel", "force": True}, "force"),
])
def test_bad_requests_get_a_readable_error_from_both_tools(env, tool, bad, fragment):
    result, error = env["writes"].call(tool, bad)
    assert result is None and fragment in error
    assert not env["db"].exists()


def test_the_write_tool_rechecks_everything_itself_without_a_preview(env):
    """The server must stay correct even when a client skips the preview: the commit validates on its own."""
    result, error = env["writes"].call(WRITE_TOOL, {"txn_id": "NOPE", "category": "Travel"})
    assert result is None and "No transaction" in error and not env["db"].exists()
    result, error = env["writes"].call(WRITE_TOOL, args(env))                      # no preview was ever called
    assert error is None and result["status"] == "applied"
    assert category_of(env["con"], env["txn"]) == "Travel" and load_categories(env["db"])["user"]


def test_changing_to_the_current_category_is_refused(env):
    env["writes"].call(WRITE_TOOL, args(env))                                      # it is now Travel
    result, error = env["writes"].call(WRITE_TOOL, args(env))
    assert result is None and "already" in error


def test_applying_twice_is_harmless(env):
    first, _ = env["writes"].call(WRITE_TOOL, args(env, "Travel"))
    env["writes"]._apply({**env["writes"]._propose(PREVIEW_TOOL, args(env, "Dining"))[0]})   # a different change, then back
    again, _ = env["writes"].call(WRITE_TOOL, args(env, "Travel"))
    assert first["status"] == again["status"] == "applied"
    assert category_of(env["con"], env["txn"]) == "Travel"


# ------------------------------------------------------------------ what the tool source reports
def test_only_the_write_tool_needs_approval(env):
    tools = env["tools"]
    assert tools.needs_approval(WRITE_TOOL)
    assert not tools.needs_approval(PREVIEW_TOOL)                    # a dry run changes nothing
    assert not any(tools.needs_approval(t.name) for t in TOOLS)      # every read tool is free to run
    assert not tools.needs_approval("not_a_tool")                    # unknown names just fail with 'Unknown tool'


def test_the_model_sees_the_write_tool_but_not_the_preview_tool(env):
    names = [s["function"]["name"] for s in env["tools"].schemas()]
    assert WRITE_TOOL in names and PREVIEW_TOOL not in names and len(names) == len(REGISTRY) + 1


def test_a_source_without_writes_has_no_write_tool_at_all(env):
    plain = LocalTools(env["con"])
    assert WRITE_TOOL not in [s["function"]["name"] for s in plain.schemas()]
    result, error = plain.call(WRITE_TOOL, args(env))
    assert result is None and "Unknown tool" in error and not plain.needs_approval(WRITE_TOOL)


def test_the_write_tool_is_not_in_the_read_only_tool_list():
    assert WRITE_TOOL not in REGISTRY and all(t.name not in (WRITE_TOOL, PREVIEW_TOOL) for t in TOOLS)


# ------------------------------------------------------------------ the graph: approve, reject, pause
def test_approved_change_is_written_and_visible_to_later_reads(env):
    chat = scripted(call(WRITE_TOOL, **args(env)), say("Done."))
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=approve_all)
    assert run.stopped_reason == "answer" and run.steps[0].result["status"] == "applied"
    assert load_categories(env["db"])["user"]                         # saved permanently
    assert category_of(env["con"], env["txn"]) == "Travel"            # and visible to the next read
    assert "applied" in chat.seen[1][-1]["content"]                   # the model was told


def test_rejected_change_writes_nothing_and_the_model_is_told(env):
    chat = scripted(call(WRITE_TOOL, **args(env)), say("Okay, left as is."))
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=reject_all)
    assert run.steps[0].result["status"] == "declined" and run.answer == "Okay, left as is."
    assert not env["db"].exists() and category_of(env["con"], env["txn"]) == "Uncategorized"
    assert "declined" in chat.seen[1][-1]["content"]


def test_with_no_approver_the_run_pauses_and_nothing_is_written(env):
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=scripted(call(WRITE_TOOL, **args(env))))
    assert run.stopped_reason == "awaiting_approval" and run.answer == "" and run.steps == []
    assert category_of(env["con"], env["txn"]) == "Uncategorized" and not env["db"].exists()


def test_a_paused_run_resumes_after_a_restart_from_the_sqlite_checkpoint(env, tmp_path):
    cp = str(tmp_path / "cp.sqlite")
    with SqliteSaver.from_conn_string(cp) as saver:                     # process 1: ask, then stop at the gate
        run = run_agent_graph("q", env["tools"], model="fake", chat_fn=scripted(call(WRITE_TOOL, **args(env))),
                              checkpointer=saver, thread_id="t-restart")
        assert run.stopped_reason == "awaiting_approval"
    con2 = get_connection(DEFAULT_DATA_DIR)                             # process 2: everything rebuilt from files
    tools2 = LocalTools(con2, writes=WriteActions(con2, env["db"]))
    with SqliteSaver.from_conn_string(cp) as saver:
        resumed = resume_agent_graph(tools2, "t-restart", model="fake", checkpointer=saver,
                                     chat_fn=scripted(say("All set.")), approver=approve_all)
    assert resumed.answer == "All set." and resumed.question == "q"
    assert resumed.steps[0].result["status"] == "applied" and load_categories(env["db"])["user"]


def test_a_paused_run_can_be_declined_after_a_restart(env):
    saver = MemorySaver()
    run_agent_graph("q", env["tools"], model="fake", chat_fn=scripted(call(WRITE_TOOL, **args(env))),
                    checkpointer=saver, thread_id="r")
    resumed = resume_agent_graph(env["tools"], "r", model="fake", checkpointer=saver,
                                 chat_fn=scripted(say("Understood.")), approver=reject_all)
    assert resumed.steps[0].result["status"] == "declined" and not env["db"].exists()


# ------------------------------------------------------------------ the gate cannot be bypassed
def test_default_deny_when_the_answer_is_missing_or_malformed(env):
    for bad_approver in (lambda p: [], lambda p: ["yes"], lambda p: [1], lambda p: [None]):
        chat = scripted(call(WRITE_TOOL, **args(env)), say("ok"))
        run = run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=bad_approver)
        assert run.steps[0].result["status"] == "declined"
    assert not env["db"].exists()


def test_the_plain_loop_can_never_run_a_gated_tool(env):
    """Choosing the plain loop must not be a way around the gate: it neither offers nor runs approval-needing tools."""
    chat = scripted(call(WRITE_TOOL, **args(env)), say("I could not change it."))
    run = run_agent("q", env["tools"], model="fake", chat_fn=chat)
    assert WRITE_TOOL not in chat.tool_names[0]                        # not even shown to the model
    assert run.steps[0].error and "needs approval" in run.steps[0].error
    assert not env["db"].exists() and category_of(env["con"], env["txn"]) == "Uncategorized"


def test_without_writes_the_model_cannot_write_at_all(env):
    chat = scripted(call(WRITE_TOOL, **args(env)), say("Could not."))
    run = run_agent_graph("q", LocalTools(env["con"]), model="fake", chat_fn=chat)
    assert WRITE_TOOL not in chat.tool_names[0]
    assert run.steps[0].error and "Unknown tool" in run.steps[0].error
    assert not env["db"].exists() and category_of(env["con"], env["txn"]) == "Uncategorized"


def test_read_only_runs_never_ask_for_approval(env):
    def explode(proposals):
        raise AssertionError("a read-only run must not ask for approval")
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=scripted(call("monthly_spend"), say("done")),
                          approver=explode)
    assert run.answer == "done" and run.steps[0].name == "monthly_spend"


def test_invalid_write_requests_do_not_ask_anyone(env):
    def explode(proposals):
        raise AssertionError("nothing valid to approve, so nobody should be asked")
    chat = scripted(call(WRITE_TOOL, txn_id="NOPE", category="Travel"), say("Could not find it."))
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=explode)
    assert run.steps[0].error and "No transaction" in run.steps[0].error and run.answer == "Could not find it."


def test_reads_in_the_same_batch_still_run_when_a_write_is_declined(env):
    chat = scripted(calls(("monthly_spend", {}), (WRITE_TOOL, args(env))), say("done"))
    run = run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=reject_all)
    by_name = {s.name: s for s in run.steps}
    assert by_name["monthly_spend"].error is None and by_name["monthly_spend"].result
    assert by_name[WRITE_TOOL].result["status"] == "declined"
    assert category_of(env["con"], env["txn"]) == "Uncategorized"


def test_the_approver_sees_what_will_change(env):
    seen = []
    chat = scripted(call(WRITE_TOOL, **args(env)), say("ok"))
    run_agent_graph("q", env["tools"], model="fake", chat_fn=chat, approver=lambda p: seen.append(p) or [False])
    (proposal,) = seen[0]
    assert proposal["tool"] == WRITE_TOOL and proposal["arguments"] == args(env)           # what was requested
    assert proposal["current_category"] == "Uncategorized" and proposal["new_category"] == "Travel"
    assert proposal["affects_transactions"] >= 1                                           # what would REALLY change
