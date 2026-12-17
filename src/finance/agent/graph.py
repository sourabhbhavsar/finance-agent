"""Milestone 7: the agent loop rebuilt as a LangGraph graph.

WHERE THIS FITS
  loop.py      the hand-written loop (still there; it is the reference the graph must match)
  graph.py     THIS FILE: the same behavior, expressed as nodes + edges + state
  Both take the same inputs and return the same AgentRun, so the CLI and the eval can use either.

THE LOOP, AS A GRAPH
                    +-----------+  tool calls requested   +-----------+
      START ------> | call_model | ---------------------> | run_tools |
                    +-----------+                          +-----------+
                         |   ^                                  |
          no tool calls  |   +----------- more steps allowed ---+
                         v                                      |
                        END <------- step limit reached --------+

  Before (loop.py)                          Now (LangGraph)
  ---------------------------------------   ---------------------------------------------
  local variables `messages`, `steps`       the STATE: a typed dict the graph carries around
  the body of the `for` loop                NODES: functions that take the state and return updates
  `if not calls: return` / `continue`       EDGES: which node runs next (conditional edges decide)
  nothing saved between iterations          a CHECKPOINTER saves the state after every node

WHAT LANGGRAPH ACTUALLY GIVES US (and why bother for a loop this small)
  1. State as data. Because everything the run knows lives in one state object, it can be saved.
  2. Checkpointing. After each node the state is written to the checkpointer (SQLite here), keyed by a
     thread_id. You can list every saved step of a run, look at the state at any step, and resume a run
     from where it stopped, even in another process.
  3. Interrupts. The graph can pause before or after a node and wait. That is what human approval is
     built from (Milestone 8): pause before a risky tool runs, show it to a person, then resume.
  The loop is the same; the difference is that the loop's progress is now saved, inspectable, and pausable.

NODE FUNCTIONS UPDATE THE STATE BY RETURNING A PARTIAL DICT
  A node returns only the keys it changes. For keys declared with a REDUCER (here `operator.add` on lists)
  the returned list is APPENDED to the existing one; for other keys the value is simply replaced.
"""
import json
import operator
import time
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance.agent.loop import AgentRun, ChatFn, Step, load_system_prompt, ollama_tool_chat
from finance.agent.sources import as_tool_source


class AgentState(TypedDict):
    """Everything the run knows. This whole object is what gets checkpointed.

    Only plain JSON-like values (dicts, lists, strings, numbers) are stored, so the checkpointer can save
    them without any custom serialization.
    """
    messages: Annotated[list, operator.add]     # the conversation; each node APPENDS to it
    steps: Annotated[list, operator.add]        # every tool call made, as plain dicts; appended to
    pending_calls: list                         # tool calls the model just asked for (replaced each time)
    model_calls: int                            # how many times the model has been called so far
    answer: str                                 # the final answer text once there is one
    stopped_reason: str                         # "" while running, then "answer" or "max_steps"


def build_graph(tools, *, model: str, chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6,
                checkpointer=None, interrupt_before: list[str] | None = None):
    """Assemble and compile the graph.

    The node functions are defined inside so they can use `tools`, `model`, `chat_fn` and `max_steps`
    directly (closures), instead of storing those in the state: state should hold only what changes per run.

    checkpointer      where state snapshots are saved (None = nothing saved).
    interrupt_before  names of nodes to pause BEFORE, e.g. ["run_tools"]. Needs a checkpointer.
    """
    source = as_tool_source(tools)
    schemas = source.schemas()          # the same tool list is sent on every model call

    def call_model(state: AgentState) -> dict:
        """Ask the model what to do next, given the whole conversation so far."""
        reply = chat_fn(model, state["messages"], schemas)
        calls = reply.get("tool_calls") or []
        n = state["model_calls"] + 1
        if not calls:
            # No tool requested: this is the final answer.
            answer = (reply.get("content") or "").strip()
            return {"messages": [{"role": "assistant", "content": answer}], "pending_calls": [],
                    "answer": answer, "stopped_reason": "answer", "model_calls": n}
        # The model wants tools. Record its request in the conversation (it must see its own earlier
        # tool calls next round) and remember the calls so run_tools knows what to execute.
        return {"messages": [{"role": "assistant", "content": reply.get("content") or "",
                              "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                             for c in calls]}],
                "pending_calls": calls, "model_calls": n}

    def run_tools(state: AgentState) -> dict:
        """Run every tool the model asked for and append the outcomes."""
        new_messages, new_steps = [], []
        for call in state["pending_calls"]:
            result, error = source.call(call["name"], call["arguments"])
            # json round-trip: guarantees the stored result is plain JSON (dates etc. become strings),
            # which is what the checkpointer needs and what the model is shown anyway.
            result = json.loads(json.dumps(result, default=str))
            new_steps.append({"name": call["name"], "arguments": call["arguments"], "result": result, "error": error})
            payload = {"error": error} if error else {"result": result}
            new_messages.append({"role": "tool", "tool_name": call["name"], "content": json.dumps(payload, default=str)})
        update = {"messages": new_messages, "steps": new_steps, "pending_calls": []}
        if state["model_calls"] >= max_steps:         # same limit as loop.py: counts MODEL calls
            update["stopped_reason"] = "max_steps"
        return update

    # ---- wiring: nodes, then edges ---------------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("run_tools", run_tools)
    graph.add_edge(START, "call_model")
    # After the model: run tools if it asked for any, otherwise we are done.
    graph.add_conditional_edges("call_model", lambda s: "run_tools" if s["pending_calls"] else END,
                                {"run_tools": "run_tools", END: END})
    # After the tools: go around again, unless the step limit was hit.
    graph.add_conditional_edges("run_tools", lambda s: END if s["stopped_reason"] == "max_steps" else "call_model",
                                {"call_model": "call_model", END: END})
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def initial_state(question: str, source, prompt_version: str) -> dict:
    """The state a run starts with: the rules (system prompt) and the user's question."""
    first, last = source.data_range()
    return {"messages": [{"role": "system", "content": load_system_prompt(prompt_version, first, last)},
                         {"role": "user", "content": question}],
            "steps": [], "pending_calls": [], "model_calls": 0, "answer": "", "stopped_reason": ""}


def run_agent_graph(question: str, tools, *, model: str, prompt_version: str = "v1",
                    chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6,
                    checkpointer=None, thread_id: str | None = None) -> AgentRun:
    """Drop-in replacement for loop.run_agent that runs the graph. Returns the same AgentRun.

    thread_id names this run inside the checkpointer. Reuse an id to find the run again later; by default
    each question gets a fresh one.
    """
    started = time.time()
    source = as_tool_source(tools)
    app = build_graph(source, model=model, chat_fn=chat_fn, max_steps=max_steps, checkpointer=checkpointer)
    # recursion_limit is LangGraph's own safety cap on node executions; ours (max_steps) is the real limit.
    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}, "recursion_limit": 4 * max_steps + 10}
    final = app.invoke(initial_state(question, source, prompt_version), config)
    steps = [Step(s["name"], s["arguments"], s["result"], s["error"]) for s in final["steps"]]
    return AgentRun(question, final["answer"], steps, final["stopped_reason"] or "max_steps",
                    round(time.time() - started, 2), final["messages"])


def run_history(app, thread_id: str) -> list[dict[str, Any]]:
    """The saved snapshots of one run, oldest first: which node ran last, what is next, how much state exists.

    This is what checkpointing buys: every step of a past run can be listed and examined afterwards.
    """
    config = {"configurable": {"thread_id": thread_id}}
    rows = []
    for snap in reversed(list(app.get_state_history(config))):       # the API yields newest first
        rows.append({"next": list(snap.next), "messages": len(snap.values.get("messages", [])),
                     "tool_calls_so_far": len(snap.values.get("steps", [])),
                     "model_calls": snap.values.get("model_calls", 0)})
    return rows
