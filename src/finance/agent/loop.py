"""Milestone 4: the agent loop, written by hand.

WHERE THIS FITS
  tools.py (what the model may call)  ->  loop.py (this file: the conversation loop)  ->  Ollama
  cli.py and evals/agent_eval.py both call run_agent() below.

    messages = [system, user question]
    repeat up to max_steps times:
        reply = model(messages, tools)
        if the reply has no tool calls  -> that is the final answer, stop
        otherwise run each tool call, append the results to messages, and go around again

Remember the model is stateless: `messages` is the agent's entire memory, and it is resent on every call.
Frameworks like LangGraph wrap this same loop with extra features (saved state, approvals, branching).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from finance.agent.hardening import FULL, Hardening
from finance.agent.sources import as_tool_source

# parents[3] = project root: this file is agent/src/finance/agent/loop.py
PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"

# A "chat function" takes (model name, messages so far, tool schemas) and returns a plain dict:
#   {"content": "text the model wrote", "tool_calls": [{"name": ..., "arguments": {...}}, ...]}
# Keeping this shape simple means the loop never depends on Ollama's own classes, and tests can pass
# in a scripted fake instead of a real model.
ChatFn = Callable[[str, list, list], dict]


def ollama_tool_chat(model: str, messages: list, tools: list) -> dict:
    """Default chat function: a local Ollama model with tool calling.

    Sends the messages plus the tool list, then converts Ollama's response object into the plain dict
    described above. temperature=0 keeps answers as repeatable as possible.
    """
    import ollama   # imported here so tests (which use a fake) do not need Ollama installed

    response = ollama.chat(model=model, messages=messages, tools=tools, options={"temperature": 0})
    message = response.message
    calls = [{"name": c.function.name, "arguments": dict(c.function.arguments or {})}
             for c in (message.tool_calls or [])]
    return {"content": message.content or "", "tool_calls": calls}


@dataclass
class Step:
    """One tool call the agent made, and what happened."""
    name: str                      # which tool the model asked for
    arguments: dict                # the arguments exactly as the model sent them
    result: Any = None             # what the tool returned (if it worked)
    error: str | None = None       # the error message (if it failed)


@dataclass
class AgentRun:
    """The full record of answering one question. The eval scores this; the CLI prints it."""
    question: str
    answer: str                    # the model's final text ('' if it never finished)
    steps: list[Step]              # every tool call, in order
    stopped_reason: str            # "answer" (finished normally) or "max_steps" (gave up)
    seconds: float
    messages: list = field(default_factory=list, repr=False)   # the complete conversation, for debugging


def load_system_prompt(version: str, first_month: str, last_month: str) -> str:
    """Read prompts/agent_<version>.txt and fill in the data range.

    The prompt contains {first_month} and {last_month} placeholders. Filling them from the real data
    gives the model a fixed meaning for phrases like "last month", and lets it add the right year to
    a question like "How much did I spend in October?".
    """
    path = PROMPT_DIR / f"agent_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"No prompt file {path}")
    return path.read_text().replace("{first_month}", first_month).replace("{last_month}", last_month)


def run_agent(question: str, tools, *, model: str, prompt_version: str = "v1",
              chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6, hardening: Hardening | None = None) -> AgentRun:
    """Answer one question by letting the model call tools until it is ready to reply.

    `tools` is a tool source (see sources.py): LocalTools, or McpTools talking to the MCP server. For
    convenience a bare DuckDB connection is also accepted and wrapped in LocalTools.

    max_steps limits the number of MODEL CALLS (not tool calls). It protects against a model that keeps
    asking for tools forever, which would otherwise burn time and money.
    """
    started = time.time()
    source = as_tool_source(tools)
    hardening = hardening or FULL            # every layer on unless a caller (the injection eval) asks otherwise
    # This loop has no approval step (the graph in graph.py does). So it must NEVER be able to run a tool that
    # needs one: such tools are not shown to the model, and a request for one is refused below. Without this,
    # choosing the plain loop would be a way around the gate.
    schemas = [s for s in source.schemas() if not source.needs_approval(s["function"]["name"])]
    # The conversation starts with the rules (system) and the user's question. Everything the model
    # will ever "know" in this run is appended to this list.
    first_month, last_month = source.data_range()
    messages: list = [{"role": "system", "content": load_system_prompt(prompt_version, first_month, last_month)},
                      {"role": "user", "content": question}]
    steps: list[Step] = []

    for _ in range(max_steps):
        # Ask the model what to do next, given the whole conversation so far.
        reply = chat_fn(model, messages, schemas)
        calls = reply.get("tool_calls") or []

        # Case 1: no tool requested -> this is the final answer. Record it and finish.
        if not calls:
            answer = (reply.get("content") or "").strip()
            messages.append({"role": "assistant", "content": answer})
            return AgentRun(question, answer, steps, "answer", round(time.time() - started, 2), messages)

        # Case 2: the model wants tools. First record its request in the conversation (the model needs
        # to see its own earlier tool calls on the next round)...
        messages.append({"role": "assistant", "content": reply.get("content") or "",
                         "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
        # ...then run each requested tool and append the outcome as a "tool" message.
        for call in calls:
            if source.needs_approval(call["name"]):
                result, error = None, (f"{call['name']} changes data and needs approval, which this loop does not "
                                       "support. Tell the user you cannot make that change here.")
            else:
                result, error = source.call(call["name"], call["arguments"])
            steps.append(Step(call["name"], call["arguments"], result, error))     # the audit trail keeps the RAW result
            # What the model reads is the hardened version (shrunk, scrubbed, labeled as untrusted: hardening.py).
            # On failure it receives the error text instead of data, so it can correct itself.
            content, _ = hardening.tool_message(call["name"], result, error)
            messages.append({"role": "tool", "tool_name": call["name"], "content": content})
        # Loop again: the model now sees the results and either answers or calls more tools.

    # Ran out of steps without a final answer.
    return AgentRun(question, "", steps, "max_steps", round(time.time() - started, 2), messages)
