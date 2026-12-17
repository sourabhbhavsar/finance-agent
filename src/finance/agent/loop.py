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

from finance.agent.tools import execute_tool, tool_schemas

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


def data_range(con) -> tuple[str, str]:
    """Return (first month, last month) present in the data, as 'YYYY-MM' strings."""
    first, last = con.execute(
        "SELECT strftime(MIN(txn_date), '%Y-%m'), strftime(MAX(txn_date), '%Y-%m') FROM transactions").fetchone()
    return first, last


def load_system_prompt(version: str, con) -> str:
    """Read prompts/agent_<version>.txt and fill in the data range.

    The prompt contains {first_month} and {last_month} placeholders. Filling them from the real data
    gives the model a fixed meaning for phrases like "last month", and lets it add the right year to
    a question like "How much did I spend in October?".
    """
    path = PROMPT_DIR / f"agent_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"No prompt file {path}")
    first, last = data_range(con)
    return path.read_text().replace("{first_month}", first).replace("{last_month}", last)


def run_agent(question: str, con, *, model: str, prompt_version: str = "v1",
              chat_fn: ChatFn = ollama_tool_chat, max_steps: int = 6) -> AgentRun:
    """Answer one question by letting the model call tools until it is ready to reply.

    max_steps limits the number of MODEL CALLS (not tool calls). It protects against a model that keeps
    asking for tools forever, which would otherwise burn time and money.
    """
    started = time.time()
    schemas = tool_schemas()   # the same tool list is sent on every model call
    # The conversation starts with the rules (system) and the user's question. Everything the model
    # will ever "know" in this run is appended to this list.
    messages: list = [{"role": "system", "content": load_system_prompt(prompt_version, con)},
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
            result, error, _ = execute_tool(con, call["name"], call["arguments"])
            steps.append(Step(call["name"], call["arguments"], result, error))
            # On failure the model receives the error text instead of data, so it can correct itself.
            payload = {"error": error} if error else {"result": result}
            messages.append({"role": "tool", "tool_name": call["name"], "content": json.dumps(payload, default=str)})
        # Loop again: the model now sees the results and either answers or calls more tools.

    # Ran out of steps without a final answer.
    return AgentRun(question, "", steps, "max_steps", round(time.time() - started, 2), messages)
