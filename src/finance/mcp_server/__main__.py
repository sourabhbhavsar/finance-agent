"""Entry point: `python -m finance.mcp_server`.

An MCP client (our agent, the Inspector, Claude Desktop) runs this command as a child process and talks to
it over stdin/stdout. You normally never run it by hand: with nothing on stdin it just waits.
"""
import argparse
import asyncio

from finance.data import get_connection
from finance.mcp_server.server import log, serve
from finance.store import DEFAULT_DB_PATH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true", help="ignore stored LLM categories")
    args = ap.parse_args()
    # Built once at startup and reused by every tool call in this session.
    con = get_connection(categories_db=None if args.rules_only else DEFAULT_DB_PATH)
    log.info("started (%s)", "rules only" if args.rules_only else "with stored categories")
    asyncio.run(serve(con))
    log.info("client disconnected, exiting")


if __name__ == "__main__":
    main()
