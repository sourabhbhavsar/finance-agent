"""Entry point: `python -m finance.mcp_server`.

An MCP client (our agent, the Inspector, Claude Desktop) runs this command as a child process and talks to
it over stdin/stdout. You normally never run it by hand: with nothing on stdin it just waits.

  python -m finance.mcp_server                    read-only: the 9 read tools
  python -m finance.mcp_server --allow-writes     also offers recategorize_transaction (and its dry-run twin)
"""
import argparse
import asyncio

from finance.agent.actions import WriteActions
from finance.data import get_connection
from finance.mcp_server.server import log, serve
from finance.store import DEFAULT_DB_PATH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true", help="ignore stored LLM categories")
    ap.add_argument("--allow-writes", action="store_true",
                    help="also publish the write tool (clients should ask a person before using it)")
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH), help="the categories SQLite file to read from and write to")
    ap.add_argument("--data-dir", default=None, help="folder with credit_card.csv and checking.csv "
                    "(default: $FINANCE_DATA_DIR, else data/synthetic)")
    args = ap.parse_args()
    # Built once at startup and reused by every tool call in this session.
    con = get_connection(args.data_dir, categories_db=None if args.rules_only else args.db)
    writes = WriteActions(con, args.db) if args.allow_writes else None
    log.info("started (%s, %s)", "rules only" if args.rules_only else "with stored categories",
             "writes ALLOWED" if writes else "read-only")
    asyncio.run(serve(con, writes=writes))
    log.info("client disconnected, exiting")


if __name__ == "__main__":
    main()
