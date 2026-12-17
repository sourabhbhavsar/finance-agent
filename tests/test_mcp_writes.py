"""Milestone 8 over MCP: the write tool lives IN the server, with annotations, and the agent's gate keys on them.

Every test starts the real server as a child process. The categories file is always a temp file.
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from finance.agent.actions import PREVIEW_TOOL, WRITE_TOOL
from finance.agent.graph import resume_agent_graph, run_agent_graph
from finance.agent.loop import run_agent
from finance.agent.sources import McpTools
from finance.agent.tools import REGISTRY
from finance.data import DEFAULT_DATA_DIR, get_connection
from finance.store import load_categories

SRC = str(Path(__file__).resolve().parents[1] / "src")


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}


def say(text):
    return {"content": text, "tool_calls": []}


def scripted(*replies):
    it = iter(replies)

    def chat(model, messages, tools):
        chat.seen.append([dict(m) for m in messages])
        chat.tool_names.append([t["function"]["name"] for t in tools])
        return next(it)
    chat.seen, chat.tool_names = [], []
    return chat


@pytest.fixture
def env(tmp_path):
    con = get_connection(DEFAULT_DATA_DIR)
    txn = con.execute("SELECT txn_id FROM transactions WHERE merchant = 'Marriott' LIMIT 1").fetchone()[0]
    return {"db": tmp_path / "cats.sqlite", "txn": txn}


def server_session(extra_args, body):
    """Run `body(session)` against a freshly spawned server started with the given extra command-line arguments."""
    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "finance.mcp_server", "--rules-only", *extra_args],
                                       env={"PYTHONPATH": SRC})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await body(session)
    return asyncio.run(go())


def approve_all(proposals):
    return [True] * len(proposals)


def reject_all(proposals):
    return [False] * len(proposals)


# ------------------------------------------------------------------ the server's own rules
def test_by_default_the_server_is_read_only_and_every_tool_says_so():
    async def body(s):
        return (await s.list_tools()).tools
    tools = server_session([], body)
    assert {t.name for t in tools} == set(REGISTRY)                             # no write tool, no preview tool
    assert all(t.annotations.readOnlyHint is True and t.annotations.destructiveHint is False for t in tools)


def test_a_read_only_server_refuses_the_write_tool_even_if_asked_directly(env):
    """The server enforces its own permissions: it cannot assume the client has an approval step."""
    async def body(s):
        return await s.call_tool(WRITE_TOOL, {"txn_id": env["txn"], "category": "Travel"})
    result = server_session(["--db", str(env["db"])], body)
    assert result.isError and "read-only" in result.content[0].text
    assert not env["db"].exists()


def test_with_allow_writes_the_server_publishes_the_write_tool_and_its_dry_run_twin(env):
    async def body(s):
        return {t.name: t for t in (await s.list_tools()).tools}
    tools = server_session(["--allow-writes", "--db", str(env["db"])], body)
    assert set(tools) == set(REGISTRY) | {WRITE_TOOL, PREVIEW_TOOL}
    write, preview = tools[WRITE_TOOL], tools[PREVIEW_TOOL]
    assert write.annotations.readOnlyHint is False and write.annotations.idempotentHint is True    # "this changes things"
    assert preview.annotations.readOnlyHint is True                                                # "this does not"
    assert preview.meta == {"preview_of": WRITE_TOOL} and write.meta is None                       # the twin points at the write


def test_a_write_is_visible_to_the_very_next_read_because_one_process_owns_the_data(env):
    """The stale-state problem of the old design: the server that writes is the server that reads."""
    async def body(s):
        async def category():
            r = await s.call_tool("search_transactions", {"merchant": "marriott"})
            return json.loads(r.content[0].text)[0]["category"]
        before = await category()
        preview = json.loads((await s.call_tool(PREVIEW_TOOL, {"txn_id": env["txn"], "category": "Travel"})).content[0].text)
        after_preview = await category()                                 # a dry run changed nothing
        applied = json.loads((await s.call_tool(WRITE_TOOL, {"txn_id": env["txn"], "category": "Travel"})).content[0].text)
        return before, preview, after_preview, applied, await category()
    before, preview, after_preview, applied, after = server_session(["--allow-writes", "--db", str(env["db"])], body)
    assert before == after_preview == "Uncategorized" and after == "Travel"
    assert preview["new_category"] == "Travel" and applied["status"] == "applied"
    assert load_categories(env["db"])["user"]                            # and it is saved for good


def test_the_server_rechecks_a_write_even_with_no_preview(env):
    async def body(s):
        return await s.call_tool(WRITE_TOOL, {"txn_id": "NOPE", "category": "Travel"})
    result = server_session(["--allow-writes", "--db", str(env["db"])], body)
    assert result.isError and "No transaction" in result.content[0].text and not env["db"].exists()


# ------------------------------------------------------------------ the agent's gate keys on the annotations
def test_the_client_derives_what_needs_approval_from_the_annotations(env):
    with McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:
        names = [s["function"]["name"] for s in tools.schemas()]
        assert WRITE_TOOL in names and PREVIEW_TOOL not in names                   # the twin is hidden from the model
        assert tools.needs_approval(WRITE_TOOL)
        assert not tools.needs_approval(PREVIEW_TOOL)
        assert not any(tools.needs_approval(n) for n in REGISTRY)
        assert not tools.needs_approval("not_a_tool")


def test_a_tool_with_no_annotations_is_treated_as_needing_approval():
    """Unknown = ask. Only an explicit readOnlyHint=True counts as safe."""
    tools = McpTools()
    tools._read_only = {"declared_safe": True, "mystery": False}                   # `mystery` had no readOnlyHint
    assert tools.needs_approval("mystery") and not tools.needs_approval("declared_safe")


def test_without_allow_writes_the_agent_has_no_write_tool(env):
    chat = scripted(call(WRITE_TOOL, txn_id=env["txn"], category="Travel"), say("Could not."))
    with McpTools(rules_only=True, db_path=env["db"]) as tools:                    # read-only server
        run = run_agent_graph("q", tools, model="fake", chat_fn=chat, approver=approve_all)
    assert WRITE_TOOL not in chat.tool_names[0]
    assert run.steps[0].error and "Unknown tool" in run.steps[0].error
    assert not env["db"].exists()


def test_approved_write_over_mcp_is_applied_and_seen_by_later_reads(env):
    seen = []
    chat = scripted(call(WRITE_TOOL, txn_id=env["txn"], category="Travel"),
                    call("search_transactions", merchant="marriott"), say("Done."))
    with McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:
        run = run_agent_graph("q", tools, model="fake", chat_fn=chat,
                              approver=lambda p: seen.append(p) or approve_all(p))
    (proposal,) = seen[0]
    assert proposal["current_category"] == "Uncategorized" and proposal["affects_transactions"] >= 1   # from the preview tool
    assert run.steps[0].result["status"] == "applied"
    assert run.steps[1].result[0]["category"] == "Travel"                          # the follow-up read sees the change
    assert load_categories(env["db"])["user"]


def test_declined_write_over_mcp_changes_nothing(env):
    chat = scripted(call(WRITE_TOOL, txn_id=env["txn"], category="Travel"), say("Left it."))
    with McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:
        run = run_agent_graph("q", tools, model="fake", chat_fn=chat, approver=reject_all)
    assert run.steps[0].result["status"] == "declined" and not env["db"].exists()


def test_invalid_write_over_mcp_never_asks_anyone(env):
    def explode(proposals):
        raise AssertionError("nothing valid to approve")
    chat = scripted(call(WRITE_TOOL, txn_id="NOPE", category="Travel"), say("Could not find it."))
    with McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:
        run = run_agent_graph("q", tools, model="fake", chat_fn=chat, approver=explode)
    assert run.steps[0].error and "No transaction" in run.steps[0].error


def test_the_plain_loop_cannot_run_the_write_tool_over_mcp_either(env):
    chat = scripted(call(WRITE_TOOL, txn_id=env["txn"], category="Travel"), say("Cannot."))
    with McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:
        run = run_agent("q", tools, model="fake", chat_fn=chat)
    assert WRITE_TOOL not in chat.tool_names[0] and "needs approval" in run.steps[0].error
    assert not env["db"].exists()


def test_a_paused_mcp_run_is_finished_by_a_brand_new_process_and_server(env, tmp_path):
    cp = str(tmp_path / "cp.sqlite")
    with SqliteSaver.from_conn_string(cp) as saver, \
            McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:      # process 1, server 1
        run = run_agent_graph("q", tools, model="fake", chat_fn=scripted(call(WRITE_TOOL, txn_id=env["txn"], category="Travel")),
                              checkpointer=saver, thread_id="mcp-restart")
        assert run.stopped_reason == "awaiting_approval" and not env["db"].exists()
    with SqliteSaver.from_conn_string(cp) as saver, \
            McpTools(rules_only=True, allow_writes=True, db_path=env["db"]) as tools:      # process 2, server 2
        resumed = resume_agent_graph(tools, "mcp-restart", model="fake", checkpointer=saver,
                                     chat_fn=scripted(say("All set.")), approver=approve_all)
    assert resumed.answer == "All set." and resumed.steps[0].result["status"] == "applied"
    assert load_categories(env["db"])["user"]
