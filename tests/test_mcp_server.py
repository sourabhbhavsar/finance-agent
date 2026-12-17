"""MCP server tests. Each test starts the real server as a child process over stdio, exactly as an agent would,
and talks to it with the SDK's client. This covers the whole path: spawn, handshake, tools/list, tools/call.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from finance.agent.tools import REGISTRY

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(coro):
    return asyncio.run(coro)


async def _session_test(body):
    """Spawn the server, do the handshake, run `body(session)`, then shut down (leaving the with-blocks)."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "finance.mcp_server", "--rules-only"],
                                   env={"PYTHONPATH": SRC})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                 # the handshake
            return await body(session)


def test_lists_every_tool_with_its_schema():
    async def body(s):
        return (await s.list_tools()).tools
    tools = _run(_session_test(body))
    assert {t.name for t in tools} == set(REGISTRY)
    by_name = {t.name: t for t in tools}
    assert "ONLY if the user named" in by_name["merchant_total"].inputSchema["properties"]["month"]["description"]
    assert by_name["month_over_month"].description == REGISTRY["month_over_month"].description


def test_call_returns_json_text():
    async def body(s):
        return await s.call_tool("spend_by_category", {"month": "2026-10"})
    result = _run(_session_test(body))
    assert not result.isError
    rows = json.loads(result.content[0].text)
    assert any(r["category"] == "Groceries" for r in rows)


def test_bad_arguments_come_back_as_an_error_the_model_can_read():
    async def body(s):
        return await s.call_tool("month_over_month", {"month": "October"})
    result = _run(_session_test(body))
    assert result.isError and "YYYY-MM" in result.content[0].text


def test_unknown_tool_and_unknown_parameter_are_errors():
    async def body(s):
        return (await s.call_tool("delete_everything", {}), await s.call_tool("top_merchants", {"bogus": 1}))
    unknown, extra = _run(_session_test(body))
    assert unknown.isError and "Unknown tool" in unknown.content[0].text
    assert extra.isError and "Valid parameters" in extra.content[0].text


def test_empty_result_hint_survives_the_trip():
    async def body(s):
        return await s.call_tool("merchant_total", {"merchant": "united", "month": "2026-11"})
    result = _run(_session_test(body))
    payload = json.loads(result.content[0].text)
    assert payload["rows"] == [] and "without it" in payload["note"]


# ------------------------------------------------------------------ the agent-side MCP client (McpTools)
def _scripted(*replies):
    """A fake model that returns the given replies in order (so no Ollama is needed)."""
    it = iter(replies)
    return lambda model, messages, tools: next(it)


def test_mcp_tools_match_the_local_tools():
    from finance.agent.sources import LocalTools, McpTools
    from finance.data import get_connection
    local = LocalTools(get_connection())
    with McpTools(rules_only=True) as remote:
        assert {s["function"]["name"] for s in remote.schemas()} == {s["function"]["name"] for s in local.schemas()}
        assert remote.data_range() == local.data_range()
        for name, args in [("spend_by_category", {"month": "2026-10"}), ("find_duplicates", {}),
                           ("merchant_total", {"merchant": "united", "month": "2026-11"})]:
            assert remote.call(name, args) == local.call(name, args), name      # same result, same shape
        result, error = remote.call("month_over_month", {"month": "August"})
        assert result is None and "YYYY-MM" in error


def test_agent_loop_runs_end_to_end_through_mcp():
    from finance.agent.loop import run_agent
    from finance.agent.sources import McpTools
    chat = _scripted({"content": "", "tool_calls": [{"name": "month_over_month", "arguments": {"month": "2026-08"}}]},
                     {"content": "Up 51%.", "tool_calls": []})
    with McpTools(rules_only=True) as tools:
        run = run_agent("q", tools, model="fake", chat_fn=chat)
    assert run.answer == "Up 51%." and run.steps[0].result["change_pct"] == 51.0


def test_connection_is_closed_after_the_with_block():
    from finance.agent.sources import McpTools
    with McpTools(rules_only=True) as tools:
        assert tools._thread.is_alive() and not tools.call("monthly_spend", {})[1]
    assert not tools._thread.is_alive()                       # the session task finished, so the child exited
    assert tools.call("monthly_spend", {})[1] == "The MCP server is not connected."


def test_failure_to_start_the_server_is_reported_not_hung(monkeypatch):
    import pytest
    from finance.agent import sources
    monkeypatch.setattr(sources.sys, "executable", "/no/such/python")
    with pytest.raises(RuntimeError, match="Could not start the MCP server"):
        with sources.McpTools(rules_only=True):
            pass


def test_several_calls_share_one_session():
    async def body(s):
        return [await s.call_tool("monthly_spend", {}), await s.call_tool("find_duplicates", {})]
    first, second = _run(_session_test(body))
    assert not first.isError and not second.isError
