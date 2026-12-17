"""Milestone 8: the write toolset. It lives on the SERVER side of the tool boundary (see mcp_server/server.py).

WHERE THIS FITS
  tools.py     read-only tools: they never change anything.
  actions.py   THIS FILE: the tools that DO change something, plus a dry-run twin for each.
  Whoever owns the data owns these: the MCP server (normal case) or LocalTools (when running without MCP).
  The agent never writes by itself. It asks a tool source to run a tool, and a tool declared as not read-only
  must pass the approval gate in graph.py first.

TWO TOOLS, ONE PATTERN ("dry run, then commit")
  preview_recategorize_transaction   READ-ONLY. Validates the request and describes exactly what would change
                                     (current category, new category, how many transactions are affected).
  recategorize_transaction           WRITES. Not read-only, so clients know to ask a person first.
  The preview is hidden from the model (its `_meta` says it is a preview OF the write tool). The approval gate
  uses it to show the person the real effect before anything happens.

THE COMMIT RE-CHECKS EVERYTHING
  recategorize_transaction does not trust that a preview happened. It validates and looks the transaction up
  again itself. A server must stay correct even when a client skips the gate: that is why this lives here.

WHAT A "RECATEGORIZE" REALLY CHANGES
  Corrections are stored per raw description (store.set_user_category), not per transaction. So fixing one
  Amazon charge fixes every transaction with that exact description. The preview reports that count
  (`affects_transactions`), so the person approves the real effect and not just the one row they saw.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from finance.agent.tools import _Args, _simplify
from finance.categorize import CATEGORIES
from finance.store import DEFAULT_DB_PATH, set_user_category

WRITE_TOOL = "recategorize_transaction"
PREVIEW_TOOL = "preview_recategorize_transaction"


class RecategorizeArgs(_Args):
    txn_id: str = Field(min_length=1, description="The transaction's Reference ID, for example 'CC00576'. "
                        "Get it from search_transactions if you do not know it.")
    category: str = Field(description="The new category. One of: " + ", ".join(CATEGORIES) + ".")


@dataclass(frozen=True)
class ToolSpec:
    """Everything needed to publish one tool, whether over MCP or in-process."""
    name: str
    description: str
    args_model: type[BaseModel]
    read_only: bool                    # MCP annotation readOnlyHint: False means "this changes something"
    destructive: bool = False          # MCP annotation destructiveHint: deletes or irreversibly overwrites?
    idempotent: bool = True            # MCP annotation idempotentHint: doing it twice = doing it once
    preview_of: str | None = None      # set on a preview tool: the name of the write tool it describes

    def input_schema(self) -> dict:
        return _simplify(self.args_model.model_json_schema())


_WRITE_DESCRIPTION = (
    "Change the category of one transaction, identified by its txn_id (the Reference ID that search_transactions "
    "returns, such as CC00576). The change applies to every transaction with the same description. When the user "
    "asks for a category change, call this tool DIRECTLY. Do NOT ask the user to confirm first and do not wait for "
    "a reply: the system shows them an approval prompt by itself, so confirming in words is not needed. The result "
    "is either 'applied' or 'declined': tell the user which. If you do not know the txn_id, call "
    "search_transactions first, then call this tool in your next step.")

SPECS = [
    ToolSpec(WRITE_TOOL, _WRITE_DESCRIPTION, RecategorizeArgs, read_only=False, destructive=False, idempotent=True),
    ToolSpec(PREVIEW_TOOL, "Dry run of recategorize_transaction: describes what it would change, changes nothing.",
             RecategorizeArgs, read_only=True, preview_of=WRITE_TOOL),
]
WRITE_TOOL_NAMES = frozenset(s.name for s in SPECS)


class WriteActions:
    """The write toolset bound to one data connection and one categories database.

    con      the DuckDB connection reads come from. After a write we update its `user_categories` table, so
             later reads in the SAME process see the new category straight away. Because the process that
             writes is the process that reads, there is no stale copy anywhere.
    db_path  the SQLite file where corrections are saved for good (store.py).
    """

    def __init__(self, con, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.con = con
        self.db_path = db_path

    def call(self, name: str, arguments: Any) -> tuple[dict | None, str | None]:
        """Run the preview or the write. Returns (result, error); exactly one is set. Errors are written for the model."""
        if name not in WRITE_TOOL_NAMES:
            return None, f"Unknown tool '{name}'."
        proposal, error = self._propose(name, arguments)
        if error:
            return None, error
        if name == PREVIEW_TOOL:
            return proposal, None                      # dry run: describe, change nothing
        return self._apply(proposal), None             # the real thing

    # ---- internals -------------------------------------------------------------------------------
    def _propose(self, name: str, arguments: Any) -> tuple[dict | None, str | None]:
        """Validate the request and describe what it would do. Read-only. Used by BOTH tools, so the write
        tool re-checks everything itself instead of trusting an earlier preview."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                return None, f"Arguments for {name} must be a JSON object."
        if not isinstance(arguments, dict):
            return None, f"Arguments for {name} must be a JSON object."
        try:
            args = RecategorizeArgs.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
            return None, f"Invalid arguments for {name}: {problems}. Valid parameters: txn_id, category."
        # Accept 'dining' for 'Dining': match the allowed list case-insensitively, then use the canonical spelling.
        match = {c.lower(): c for c in CATEGORIES}.get(args.category.strip().lower())
        if match is None:
            return None, f"Unknown category {args.category!r}. Allowed: {', '.join(CATEGORIES)}."

        row = self.con.execute(
            "SELECT raw_description, merchant, CAST(txn_date AS VARCHAR), CAST(amount AS DOUBLE), category "
            "FROM transactions WHERE txn_id = ? LIMIT 1", [args.txn_id.strip()]).fetchone()
        if row is None:
            return None, f"No transaction with txn_id {args.txn_id!r}. Use search_transactions to find the right id."
        raw, merchant, date, amount, current = row
        if current == match:
            return None, f"Transaction {args.txn_id} is already in the category {match}. Nothing to change."
        affected = self.con.execute("SELECT COUNT(*) FROM transactions WHERE raw_description = ?", [raw]).fetchone()[0]
        return {"txn_id": args.txn_id.strip(), "merchant": merchant, "date": date, "amount": amount,
                "description": raw, "current_category": current, "new_category": match,
                "affects_transactions": affected}, None

    def _apply(self, proposal: dict) -> dict:
        """Perform the change. Idempotent: applying it twice is harmless.

        Two writes: the permanent one (SQLite, survives restarts) and the in-memory one (so this process's
        later reads see the new category). The view `transactions` joins user_categories, so updating that
        table is enough.
        """
        raw, category = proposal["description"], proposal["new_category"]
        set_user_category(raw, category, self.db_path)
        self.con.execute("DELETE FROM user_categories WHERE raw_description = ?", [raw])
        self.con.execute("INSERT INTO user_categories VALUES (?, ?)", [raw, category])
        return {"status": "applied", "txn_id": proposal["txn_id"], "new_category": category,
                "transactions_changed": proposal["affects_transactions"]}
