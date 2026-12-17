"""Persistent category storage (SQLite). One row per distinct raw description.

WHERE THIS FITS
  ingest.py writes LLM predictions here  ->  store.py (this file)  ->  data.py reads them into the
  `transactions` view. You can also write corrections with set_user_category().

Why SQLite and not a CSV or JSON file? We need to update individual rows safely (upsert) and look
things up quickly, and SQLite ships with Python, so there is nothing to install.

source = 'llm'  : predicted by the model during ingestion (can be re-predicted later)
source = 'user' : a correction made by you; an LLM prediction never overwrites it

Precedence when the `transactions` view is built (see data.py):
    user correction > known-merchant rule > LLM prediction > 'Uncategorized'
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from finance.categorize import CATEGORIES

# data/derived/ is for generated files. *.sqlite is in .gitignore, so this never reaches Git.
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "derived" / "finance.sqlite"


def _connect(path: str | Path) -> sqlite3.Connection:
    """Open the database (creating the folder, file and table on first use)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    # raw_description is the PRIMARY KEY: at most one stored category per description, which is
    # what makes "insert or update" (upsert) possible below. The CHECK restricts `source`.
    db.execute("""CREATE TABLE IF NOT EXISTS categories (
        raw_description TEXT PRIMARY KEY,
        category        TEXT NOT NULL,
        source          TEXT NOT NULL CHECK (source IN ('llm', 'user')),
        model           TEXT,
        prompt_version  TEXT,
        updated_at      TEXT NOT NULL)""")
    return db


def _now() -> str:
    """Current UTC time as an ISO string, e.g. '2026-12-13T18:16:38+00:00'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check(category: str) -> None:
    """Refuse anything that is not one of the 13 allowed categories."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}. Allowed: {', '.join(CATEGORIES)}")


def save_llm_category(description: str, category: str, model: str, prompt_version: str,
                      db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Store a model prediction. Never overwrites a user correction.

    We record which model and prompt produced it, so if you switch to a better model later you can
    re-categorize everything that came from the old one and leave corrections alone.
    """
    _check(category)
    db = _connect(db_path)
    try:
        # INSERT ... ON CONFLICT is an "upsert": insert a new row, or update the existing row for this
        # description. The WHERE on the UPDATE part is the safety rule: if the existing row came from
        # you (source = 'user'), do nothing.
        db.execute("""INSERT INTO categories VALUES (?, ?, 'llm', ?, ?, ?)
                      ON CONFLICT(raw_description) DO UPDATE SET
                          category = excluded.category, model = excluded.model,
                          prompt_version = excluded.prompt_version, updated_at = excluded.updated_at
                      WHERE categories.source <> 'user'""",
                   (description, category, model, prompt_version, _now()))
        db.commit()
    finally:
        db.close()   # always close, even if the insert raised


def set_user_category(description: str, category: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Store a correction. This always wins: it replaces any existing row and marks it source='user'.

    Clears model and prompt_version because this value came from a person, not a model.
    """
    _check(category)
    db = _connect(db_path)
    try:
        db.execute("""INSERT INTO categories VALUES (?, ?, 'user', NULL, NULL, ?)
                      ON CONFLICT(raw_description) DO UPDATE SET
                          category = excluded.category, source = 'user',
                          model = NULL, prompt_version = NULL, updated_at = excluded.updated_at""",
                   (description, category, _now()))
        db.commit()
    finally:
        db.close()


def load_categories(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, dict[str, str]]:
    """Return {'user': {description: category}, 'llm': {...}}. Empty if the file does not exist.

    data.get_connection() calls this to fill the two lookup tables behind the `transactions` view.
    The file-exists check avoids creating an empty database just by reading.
    """
    out: dict[str, dict[str, str]] = {"user": {}, "llm": {}}
    if not Path(db_path).exists():
        return out
    db = _connect(db_path)
    try:
        for desc, cat, source in db.execute("SELECT raw_description, category, source FROM categories"):
            out[source][desc] = cat
    finally:
        db.close()
    return out


def needs_review(db_path: str | Path = DEFAULT_DB_PATH) -> list[str]:
    """Descriptions the model put in 'Other': candidates for you to correct.

    Skips any you have already corrected. `python -m finance.ingest --review` prints this list.
    """
    cats = load_categories(db_path)
    return sorted(d for d, c in cats["llm"].items() if c == "Other" and d not in cats["user"])
