"""Milestones 7 and 8: the agent loop as a LangGraph graph, with a human-approval gate for writes.

WHERE THIS FITS
  loop.py      the hand-written loop (still there; it is the reference the graph must match)
  graph.py     THIS FILE: the same behavior, expressed as nodes + edges + state, plus approval
  actions.py   the write tools the gate protects
  Both loops take the same inputs and return the same AgentRun, so the CLI and the eval can use either.

THE LOOP, AS A GRAPH
                    +-----------+  read-only tools   +-----------+
      START ------> | call_model | -----------------> | run_tools |
                    +-----------+                     +-----------+
                      |   |   ^                            ^  |
       no tool calls  |   |   +---- more steps allowed ----+--+
                      v   |                                |  step limit reached
                     END  | a WRITE was requested          |      |
                          v                                |      v
                     +----------+  (reads in the same      |     END
                     | approval | -- batch continue) ------+
                     +----------+
                       pauses here with interrupt() until a person approves or declines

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
  3. Interrupts. A node can call interrupt(payload): the graph saves its state and STOPS, handing the payload
     to whoever started the run. Later, invoke(Command(resume=answer)) continues from exactly that point, and
     interrupt() returns `answer` inside the node. That is how approval works here.

HOW THE APPROVAL GATE WORKS (a hard guardrail, not a prompt rule)
  * The gate knows no tool names. It asks the tool source `needs_approval(name)`, which is true for any tool NOT
    declared read-only (for MCP: the readOnlyHint annotation the server published). Unknown or unannotated = ask.
  * The router sends every such call to the `approval` node, never straight to run_tools.
  * To show the person the real effect, the node asks the source for a `preview` (a dry-run tool on the server).
  * The `approval` node is the only place that runs a gated tool, and only after interrupt() returns True.
  * Anything other than an explicit True (missing answer, wrong length, an error) counts as "declined".
  * The plain loop in loop.py hides and refuses gated tools, so picking that loop is no way around the gate.
  * The SERVER still enforces its own rules (it can refuse writes entirely): see mcp_server/server.py.

NODE FUNCTIONS UPDATE THE STATE BY RETURNING A PARTIAL DICT
  A node returns only the keys it changes. For keys declared with a REDUCER (here `operator.add` on lists)
  the returned list is APPENDED to the existing one; for other keys the value is simply replaced.
"""
import json
import operator
import time
import uuid
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from finance.agent.hardening import BLOCK_MESSAGE, FULL, Hardening
from finance.agent.loop import AgentRun, ChatFn, Step, load_system_prompt, ollama_tool_chat
from finance.agent.sources import as_tool_source

# An approver is any function that takes the list of proposals and returns one True/False per proposal.
# The CLI's approver asks a person; the evals use fixed policies; tests use fakes.
Approver = Callable[[list[dict]], list[bool]]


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
    flags: Annotated[list, operator.add]        # tool results that looked like instructions (hardening.py); appended to


def build_graph(tools, *, model: str, chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6,
                checkpointer=None, interrupt_before: list[str] | None = None, hardening: Hardening | None = None):
    """Assemble and compile the graph.

    The node functions are defined inside so they can use `tools`, `model`, `chat_fn` and `max_steps`
    directly (closures), instead of storing those in the state: state should hold only what changes per run.

    checkpointer      where state snapshots are saved (None = nothing saved). Required for interrupts.
    interrupt_before  names of nodes to pause BEFORE (a plain breakpoint, used in the Milestone 7 tests).

    Whether the model can change anything is decided by the TOOL SOURCE: if it publishes a tool that is not
    read-only, that tool is offered to the model and every call to it goes through the approval node.
    """
    source = as_tool_source(tools)
    hardening = hardening or FULL       # every defense layer on unless a caller (the injection eval) says otherwise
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
        # tool calls next round) and remember the calls so the next node knows what to execute.
        return {"messages": [{"role": "assistant", "content": reply.get("content") or "",
                              "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                             for c in calls]}],
                "pending_calls": calls, "model_calls": n}

    def approval(state: AgentState) -> dict:
        """The gate. Handles the calls that need approval in this step; leaves the rest for run_tools.

        Order of events (important, because LangGraph RE-RUNS this node from the top when it resumes):
          1. For every gated call, ask the source for a preview (what would change). Previews are read-only, so
             running them twice is harmless. A call the server rejects here (bad id, bad category) never reaches
             the person: the model just gets the error and can fix its call.
          2. interrupt(proposals): the first time, the graph pauses here and the proposals go to the caller.
             On resume the same line RETURNS the person's decisions instead of pausing.
          3. Only now, for each approved proposal, run the real tool.
        """
        pending = state["pending_calls"]
        gated = [c for c in pending if source.needs_approval(c["name"])]
        reads = [c for c in pending if not source.needs_approval(c["name"])]

        flags = state["flags"]
        checked = []                                          # (call, proposal, error)
        for c in gated:
            if flags and hardening.block:
                # TAINT RULE (structural, does not depend on the model): data read earlier in this run looked like
                # an instruction, so no change may happen in this run, whatever the model now asks for.
                checked.append((c, None, BLOCK_MESSAGE))
                continue
            details, error = source.preview(c["name"], c["arguments"])
            # The proposal always says which tool and which arguments, plus whatever the preview added.
            proposal = None if error else {"tool": c["name"], "arguments": c["arguments"], **details}
            if proposal is not None and flags:
                # Not blocked, but a human should know WHY this change may have been proposed.
                proposal["warning"] = ("Earlier in this run a tool result contained text that looked like an "
                                       f"instruction: {flags[0]}. Check that this is a change YOU asked for.")
            checked.append((c, proposal, error))
        proposals = [p for _, p, _ in checked if p is not None]
        decisions = interrupt({"proposals": proposals}) if proposals else []
        decisions = decisions if isinstance(decisions, list) else []                  # anything odd = no approvals

        new_messages, new_steps, i = [], [], 0
        for call, proposal, error in checked:
            if error:
                result = None                                  # invalid request: the model gets the error, no one is asked
            else:
                # Default deny: only an explicit True approves. A missing or malformed answer declines.
                approved = i < len(decisions) and decisions[i] is True
                i += 1
                if approved:
                    result, error = source.call(call["name"], call["arguments"])   # the server re-validates and applies
                else:
                    result = {"status": "declined", "tool": call["name"],
                              "message": "The user declined this change. Nothing was modified. "
                                         "Do not try again unless asked."}
            new_steps.append({"name": call["name"], "arguments": call["arguments"], "result": result, "error": error})
            payload = {"error": error} if error else {"result": result}
            new_messages.append({"role": "tool", "tool_name": call["name"], "content": json.dumps(payload, default=str)})
        return {"messages": new_messages, "steps": new_steps, "pending_calls": reads}

    def run_tools(state: AgentState) -> dict:
        """Run every read-only tool the model asked for and append the outcomes."""
        new_messages, new_steps, new_flags = [], [], []
        for call in state["pending_calls"]:
            result, error = source.call(call["name"], call["arguments"])
            # json round-trip: guarantees the stored result is plain JSON (dates etc. become strings),
            # which is what the checkpointer needs and what the model is shown anyway.
            result = json.loads(json.dumps(result, default=str))
            new_steps.append({"name": call["name"], "arguments": call["arguments"], "result": result, "error": error})
            # The audit trail above keeps the RAW result; what the model reads is the hardened version, and any
            # instruction-like text found on the way is remembered in `flags` for the approval gate to use.
            content, flagged = hardening.tool_message(call["name"], result, error)
            new_flags.extend(flagged)
            new_messages.append({"role": "tool", "tool_name": call["name"], "content": content})
        update = {"messages": new_messages, "steps": new_steps, "pending_calls": [], "flags": new_flags}
        if state["model_calls"] >= max_steps:         # same limit as loop.py: counts MODEL calls
            update["stopped_reason"] = "max_steps"
        return update

    def route_after_model(state: AgentState) -> str:
        """Where to go once the model has spoken. THE GATE: any call that needs approval goes to `approval`."""
        calls = state["pending_calls"]
        if not calls:
            return END
        if any(source.needs_approval(c["name"]) for c in calls):
            return "approval"
        return "run_tools"

    # ---- wiring: nodes, then edges ---------------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("approval", approval)
    graph.add_node("run_tools", run_tools)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", route_after_model,
                                {"run_tools": "run_tools", "approval": "approval", END: END})
    graph.add_edge("approval", "run_tools")     # after the writes are handled, any read calls in the batch run
    # After the tools: go around again, unless the step limit was hit.
    graph.add_conditional_edges("run_tools", lambda s: END if s["stopped_reason"] == "max_steps" else "call_model",
                                {"call_model": "call_model", END: END})
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def initial_state(question: str, source, prompt_version: str) -> dict:
    """The state a run starts with: the rules (system prompt) and the user's question."""
    first, last = source.data_range()
    return {"messages": [{"role": "system", "content": load_system_prompt(prompt_version, first, last)},
                         {"role": "user", "content": question}],
            "steps": [], "pending_calls": [], "model_calls": 0, "answer": "", "stopped_reason": "", "flags": []}


def pending_proposals(app, config) -> list[dict] | None:
    """If the run is paused waiting for approval, return the proposals it is waiting on; otherwise None.

    This reads the SAVED checkpoint, so it works in a different process from the one that started the run.
    """
    snap = app.get_state(config)
    if not snap.next or not snap.interrupts:
        return None
    return snap.interrupts[0].value["proposals"]


def _drive(app, config, first_input, approver: Approver | None) -> tuple[dict, bool]:
    """Run the graph until it finishes or needs a decision nobody is here to give. Returns (state, paused).

    first_input is the starting state for a new run, or None when continuing a run that is already paused.
    Each pass of the loop: if the graph is paused, ask the approver and resume it with the answers.
    """
    out = app.invoke(first_input, config) if first_input is not None else None
    while True:
        proposals = pending_proposals(app, config) if app.checkpointer else None
        if proposals is None:
            break                                         # finished (or nothing to resume)
        if approver is None:
            return app.get_state(config).values, True     # leave it paused; resume later (maybe elsewhere)
        out = app.invoke(Command(resume=list(approver(proposals))), config)
    values = app.get_state(config).values if app.checkpointer else out
    return values, False


def _to_run(question: str, final: dict, paused: bool, started: float) -> AgentRun:
    """Convert the final graph state into the AgentRun the CLI and the eval understand."""
    steps = [Step(s["name"], s["arguments"], s["result"], s["error"]) for s in final["steps"]]
    reason = "awaiting_approval" if paused else (final["stopped_reason"] or "max_steps")
    return AgentRun(question, final["answer"], steps, reason, round(time.time() - started, 2), final["messages"])


def run_agent_graph(question: str, tools, *, model: str, prompt_version: str = "v1",
                    chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6,
                    checkpointer=None, thread_id: str | None = None,
                    approver: Approver | None = None, hardening: Hardening | None = None) -> AgentRun:
    """Drop-in replacement for loop.run_agent that runs the graph. Returns the same AgentRun.

    thread_id names this run inside the checkpointer. Reuse an id to find the run again later; by default
    each question gets a fresh one.

    approver decides each proposal for a tool that needs approval (True = go ahead). With no approver, such a
    call PAUSES the run: stopped_reason is "awaiting_approval", nothing has been changed, and
    resume_agent_graph() can finish it later.
    """
    started = time.time()
    source = as_tool_source(tools)
    if checkpointer is None:
        checkpointer = MemorySaver()              # interrupts need somewhere to save the paused state
    app = build_graph(source, model=model, chat_fn=chat_fn, max_steps=max_steps, checkpointer=checkpointer,
                      hardening=hardening)
    config = _config(thread_id, max_steps)
    final, paused = _drive(app, config, initial_state(question, source, prompt_version), approver)
    return _to_run(question, final, paused, started)


def resume_agent_graph(tools, thread_id: str, *, model: str, checkpointer,
                       chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6,
                       approver: Approver | None = None, hardening: Hardening | None = None) -> AgentRun:
    """Continue a run that paused for approval, possibly started by a different process.

    Needs the same checkpointer (e.g. the same SQLite file) and thread_id as the original run, and a tool
    source that publishes the same tools.
    """
    started = time.time()
    app = build_graph(as_tool_source(tools), model=model, chat_fn=chat_fn, max_steps=max_steps,
                      checkpointer=checkpointer, hardening=hardening)
    config = _config(thread_id, max_steps)
    final, paused = _drive(app, config, None, approver)
    question = next((m["content"] for m in final["messages"] if m["role"] == "user"), "")
    return _to_run(question, final, paused, started)


def _config(thread_id: str | None, max_steps: int) -> dict:
    # recursion_limit is LangGraph's own safety cap on node executions; ours (max_steps) is the real limit.
    return {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}, "recursion_limit": 4 * max_steps + 10}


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
