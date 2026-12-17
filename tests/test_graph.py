"""Milestone 7 tests: the graph must behave exactly like the hand-written loop, plus checkpointing."""
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance.agent.graph import build_graph, initial_state, run_agent_graph, run_history
from finance.agent.loop import run_agent
from finance.agent.sources import LocalTools
from finance.data import DEFAULT_DATA_DIR, get_connection


@pytest.fixture(scope="module")
def con():
    return get_connection(DEFAULT_DATA_DIR)


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}


def say(text):
    return {"content": text, "tool_calls": []}


def scripted(*replies):
    """A fake model that returns the given replies in order and records the messages it was shown."""
    it = iter(replies)

    def chat(model, messages, tools):
        chat.seen.append([dict(m) for m in messages])
        return next(it)
    chat.seen = []
    return chat


def both(con, replies, **kw):
    """Run the same scripted conversation through the loop and the graph."""
    loop_run = run_agent("q", con, model="fake", chat_fn=scripted(*replies), **kw)
    graph_run = run_agent_graph("q", con, model="fake", chat_fn=scripted(*replies), **kw)
    return loop_run, graph_run


def test_graph_matches_the_loop_on_a_tool_then_answer_run(con):
    a, b = both(con, [call("spend_by_category", month="2026-03"), say("Groceries were X.")])
    assert (a.answer, a.stopped_reason) == (b.answer, b.stopped_reason) == ("Groceries were X.", "answer")
    assert [(s.name, s.arguments, s.result, s.error) for s in a.steps] == \
           [(s.name, s.arguments, s.result, s.error) for s in b.steps]
    assert a.messages == b.messages                       # even the conversation the model saw is identical


def test_graph_matches_the_loop_when_an_error_is_fed_back(con):
    a, b = both(con, [call("spend_by_category", month="March"), call("spend_by_category", month="2026-03"), say("done")])
    assert b.steps[0].error and b.steps[1].error is None and b.answer == "done"
    assert a.messages == b.messages


def test_graph_matches_the_loop_at_the_step_limit(con):
    a, b = both(con, [call("monthly_spend")] * 10, max_steps=3)
    assert (b.stopped_reason, b.answer, len(b.steps)) == (a.stopped_reason, a.answer, len(a.steps)) == ("max_steps", "", 3)


def test_graph_handles_a_direct_answer_without_tools(con):
    run = run_agent_graph("hello", con, model="fake", chat_fn=scripted(say("I can't help with that.")))
    assert run.steps == [] and run.stopped_reason == "answer"


def test_graph_works_with_a_tool_source_not_just_a_connection(con):
    run = run_agent_graph("q", LocalTools(con), model="fake", chat_fn=scripted(call("find_duplicates"), say("ok")))
    assert run.steps[0].name == "find_duplicates"


def test_every_node_is_checkpointed_and_listed_in_the_history(con):
    saver = MemorySaver()
    chat = scripted(call("monthly_spend"), say("done"))
    run_agent_graph("q", con, model="fake", chat_fn=chat, checkpointer=saver, thread_id="t1")
    app = build_graph(con, model="fake", chat_fn=chat, checkpointer=saver)
    history = run_history(app, "t1")
    # input -> after call_model -> after run_tools -> after call_model (answer) -> end
    assert len(history) >= 4
    assert history[0]["next"] == ["__start__"] or history[0]["next"] == ["call_model"]
    assert history[-1]["next"] == [] and history[-1]["tool_calls_so_far"] == 1
    assert [h["tool_calls_so_far"] for h in history] == sorted(h["tool_calls_so_far"] for h in history)


def test_a_run_can_be_paused_before_tools_and_resumed(con):
    """The mechanism behind human approval (Milestone 8): stop before run_tools, then continue."""
    saver = MemorySaver()
    chat = scripted(call("monthly_spend"), say("all done"))
    app = build_graph(con, model="fake", chat_fn=chat, checkpointer=saver, interrupt_before=["run_tools"])
    config = {"configurable": {"thread_id": "pause"}}

    app.invoke(initial_state("q", LocalTools(con), "v1"), config)
    paused = app.get_state(config)
    assert paused.next == ("run_tools",)                   # stopped, waiting
    assert paused.values["steps"] == []                    # the tool has NOT run yet
    assert paused.values["pending_calls"][0]["name"] == "monthly_spend"   # but we can see what it wants to do

    final = app.invoke(None, config)                       # resume from the saved checkpoint
    assert final["answer"] == "all done" and len(final["steps"]) == 1


def test_a_paused_run_survives_a_new_graph_object(con, tmp_path):
    """Resuming does not need the original in-memory objects: the checkpoint file is enough."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    db = str(tmp_path / "cp.sqlite")
    config = {"configurable": {"thread_id": "persist"}}
    with SqliteSaver.from_conn_string(db) as saver:
        app = build_graph(con, model="fake", chat_fn=scripted(call("monthly_spend")), checkpointer=saver,
                          interrupt_before=["run_tools"])
        app.invoke(initial_state("q", LocalTools(con), "v1"), config)
    with SqliteSaver.from_conn_string(db) as saver:        # a brand-new saver and graph, same file
        app = build_graph(con, model="fake", chat_fn=scripted(say("resumed")), checkpointer=saver)
        assert app.get_state(config).next == ("run_tools",)
        assert app.invoke(None, config)["answer"] == "resumed"
