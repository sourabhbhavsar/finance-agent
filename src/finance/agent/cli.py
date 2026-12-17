"""Ask the agent a question from the terminal and watch what it does.

WHERE THIS FITS
  A thin command-line wrapper around the agent. It adds no logic of its own: it picks the tool source, runs the
  graph loop, and prints every tool call so you can see how the agent behaves.
  __main__.py makes `python -m finance.agent` run main() below.

HOW IT RUNS BY DEFAULT (the finished architecture, no flags needed)
  * tools come from the MCP server (a child process that starts and stops with the question)
  * the loop is the LangGraph graph, with a checkpoint saved after every step
  * the one write action (recategorize a transaction) is available, and ALWAYS asks you first

  python -m finance.agent "How much did I spend on groceries in October 2026?"
  python -m finance.agent "Put my Marriott charge in the Travel category"        # you get a y/N prompt
  python -m finance.agent --resume <thread id>                                   # finish a run that was paused

THE ONLY FLAGS
  --model M        which Ollama model to use
  --resume ID      continue a run that paused while waiting for your approval
  --read-only      do not offer the write action at all
  --local          run the tools inside this process instead of through the MCP server (handy for debugging)
  --verbose        also show the MCP server's log lines and the saved checkpoints

SETTINGS THAT RARELY CHANGE ARE ENVIRONMENT VARIABLES (so they stay out of your way)
  FINANCE_PROMPT=v2           which prompts/agent_<v>.txt to use
  FINANCE_MAX_STEPS=6         limit on model calls per question
  FINANCE_RULES_ONLY=1        ignore stored LLM categories and use only the rule-based ones
  FINANCE_CHECKPOINT_DB=path  where checkpoints are saved
  FINANCE_HARDENING=full      'off' removes the prompt-injection defenses (only to demonstrate an attack)
  (FINANCE_DATA_DIR, from data.py, still chooses which CSVs to read.)

If there is no terminal to ask you on (for example the output is piped), a write simply PAUSES the run and
prints the --resume command, instead of waiting forever.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from finance.agent.actions import WriteActions
from finance.agent.graph import build_graph, resume_agent_graph, run_agent_graph, run_history
from finance.agent.hardening import Hardening
from finance.agent.sources import LocalTools, McpTools
from finance.data import get_connection
from finance.store import DEFAULT_DB_PATH

# Checkpoints live next to the other generated files; *.sqlite is gitignored.
DEFAULT_CHECKPOINT_DB = DEFAULT_DB_PATH.parent / "checkpoints.sqlite"


def ask_person(proposals: list[dict]) -> list[bool]:
    """The approver used by the terminal: show each proposed change and wait for y/n. Anything but y/yes = no."""
    answers = []
    for p in proposals:
        print("\n--- The agent wants to change your data ---")
        print(f"  tool        : {p['tool']}({json.dumps(p['arguments'])})")
        # The preview (from the server's dry-run tool) says what would REALLY change. Show it when we have it.
        if p.get("warning"):
            print(f"  WARNING     : {p['warning']}")
        if "current_category" in p:
            print(f"  transaction : {p['txn_id']}  {p['merchant']}  {p['date']}  ${abs(p['amount']):,.2f}")
            print(f"  description : {p['description']}")
            print(f"  category    : {p['current_category']}  ->  {p['new_category']}")
            print(f"  scope       : applies to {p['affects_transactions']} transaction(s) with this exact description")
        answers.append(input("Approve this change? [y/N] ").strip().lower() in ("y", "yes"))
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the finance agent a question. Run with no flags for the full setup.")
    ap.add_argument("question", nargs="?", help="the question, in quotes (not needed with --resume)")
    ap.add_argument("--model", default="qwen3:4b-instruct", help="which Ollama model to use")
    ap.add_argument("--resume", metavar="THREAD_ID", help="continue a run that paused for your approval")
    ap.add_argument("--read-only", action="store_true", help="do not offer the write action")
    ap.add_argument("--local", action="store_true", help="run tools in this process instead of through the MCP server")
    ap.add_argument("--verbose", action="store_true", help="show the MCP server's logs and the saved checkpoints")
    args = ap.parse_args()
    if not args.question and not args.resume:
        ap.error("give a question, or --resume THREAD_ID")

    # Settings that rarely change come from the environment (see the module docstring).
    prompt = os.environ.get("FINANCE_PROMPT", "v2")
    max_steps = int(os.environ.get("FINANCE_MAX_STEPS", "6"))
    rules_only = os.environ.get("FINANCE_RULES_ONLY", "") not in ("", "0")
    checkpoint_db = os.environ.get("FINANCE_CHECKPOINT_DB", str(DEFAULT_CHECKPOINT_DB))
    hardening = Hardening.named(os.environ.get("FINANCE_HARDENING", "full"))    # 'off' only to demonstrate an attack
    writes = not args.read_only
    # Ask on the terminal when there is one; otherwise leave a write paused so --resume can finish it.
    approver = ask_person if sys.stdin.isatty() else None

    # ExitStack lets us enter whichever `with` blocks we need and close them all, in order, at the end.
    with contextlib.ExitStack() as stack:
        if args.local:
            # In-process tools. By default the agent sees your stored LLM categories (if ingest has been run).
            con = get_connection(categories_db=None if rules_only else DEFAULT_DB_PATH)
            tools = LocalTools(con, writes=WriteActions(con, DEFAULT_DB_PATH) if writes else None)
        else:
            # The `with` block IS the server's lifetime: the child process is spawned on entry, the handshake is
            # done, and when the block ends (one question answered) the connection closes and the server exits.
            # Without writes the server is started read-only: it does not even list the write tool.
            tools = stack.enter_context(McpTools(rules_only=rules_only, allow_writes=writes,
                                                 db_path=DEFAULT_DB_PATH, server_logs=args.verbose))

        Path(checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
        saver = stack.enter_context(SqliteSaver.from_conn_string(checkpoint_db))
        if args.resume:
            thread_id = args.resume
            run = resume_agent_graph(tools, thread_id, model=args.model, checkpointer=saver,
                                     max_steps=max_steps, approver=approver, hardening=hardening)
        else:
            thread_id = uuid.uuid4().hex
            run = run_agent_graph(args.question, tools, model=args.model, prompt_version=prompt,
                                  max_steps=max_steps, checkpointer=saver, thread_id=thread_id, approver=approver,
                                  hardening=hardening)
        history = run_history(build_graph(tools, model=args.model, checkpointer=saver), thread_id)

    # Show the agent's work: each tool call with its arguments, and a shortened view of the result.
    for i, step in enumerate(run.steps, 1):
        print(f"step {i}: {step.name}({json.dumps(step.arguments)})")
        shown = f"ERROR: {step.error}" if step.error else json.dumps(step.result, default=str)
        print(f"        -> {shown[:300]}{'...' if len(shown) > 300 else ''}")
    if run.stopped_reason == "awaiting_approval":
        print("\nPaused: the agent is waiting for your approval. Nothing has been changed.\n"
              f"Continue with:  python -m finance.agent --resume {thread_id}")
    else:
        print(f"\n{run.answer or '(no answer: hit the step limit)'}")
    print(f"\n[{run.stopped_reason} | {len(run.steps)} tool calls | {run.seconds}s | thread {thread_id}]")
    if args.verbose:
        print(f"[{len(history)} checkpoints saved in {checkpoint_db}]")
        for i, h in enumerate(history):
            print(f"  checkpoint {i}: next={h['next'] or 'END'} messages={h['messages']} "
                  f"model_calls={h['model_calls']} tool_calls={h['tool_calls_so_far']}")


if __name__ == "__main__":
    main()
