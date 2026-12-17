"""Ask the agent a question from the terminal and watch what it does.

WHERE THIS FITS
  A thin command-line wrapper around loop.run_agent(). It adds no logic of its own: it builds a data
  connection, runs the agent, and prints every tool call so you can see how the loop behaves.
  __main__.py makes `python -m finance.agent` run main() below.

  python -m finance.agent "How much did I spend on groceries in October 2026?"
  python -m finance.agent "Any unusual charges?" --model qwen3:4b-instruct --rules-only
"""
from __future__ import annotations

import argparse
import json

from finance.agent.loop import run_agent
from finance.agent.sources import McpTools
from finance.data import get_connection
from finance.store import DEFAULT_DB_PATH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")                                            # the question, in quotes
    ap.add_argument("--model", default="qwen3:4b-instruct")                # which Ollama model to use
    ap.add_argument("--prompt", default="v1")                              # which prompts/agent_<v>.txt
    ap.add_argument("--max-steps", type=int, default=6)                    # model-call limit
    ap.add_argument("--rules-only", action="store_true", help="ignore stored LLM categories")
    ap.add_argument("--mcp", action="store_true", help="get the tools from the MCP server (a child process)")
    ap.add_argument("--server-logs", action="store_true", help="with --mcp: show the server's log lines")
    args = ap.parse_args()

    if args.mcp:
        # The `with` block IS the server's lifetime: the child process is spawned on entry, the handshake is
        # done, and when the block ends (one question answered) the connection closes and the server exits.
        with McpTools(rules_only=args.rules_only, server_logs=args.server_logs) as tools:
            run = run_agent(args.question, tools, model=args.model, prompt_version=args.prompt,
                            max_steps=args.max_steps)
    else:
        # By default the agent sees your stored LLM categories (if the ingest step has been run).
        # --rules-only gives the deterministic view that the evals use.
        con = get_connection(categories_db=None if args.rules_only else DEFAULT_DB_PATH)
        run = run_agent(args.question, con, model=args.model, prompt_version=args.prompt, max_steps=args.max_steps)

    # Show the agent's work: each tool call with its arguments, and a shortened view of the result.
    for i, step in enumerate(run.steps, 1):
        print(f"step {i}: {step.name}({json.dumps(step.arguments)})")
        shown = f"ERROR: {step.error}" if step.error else json.dumps(step.result, default=str)
        print(f"        -> {shown[:300]}{'...' if len(shown) > 300 else ''}")
    print(f"\n{run.answer or '(no answer: hit the step limit)'}")
    print(f"\n[{run.stopped_reason} | {len(run.steps)} tool calls | {run.seconds}s]")


if __name__ == "__main__":
    main()
