"""Pre-processing step: categorize NEW descriptions with the LLM and store the results.

WHERE THIS FITS
  data.py (which descriptions are uncategorized?) -> ingest.py (this file) -> categorize.py (ask the model)
                                                                          -> store.py (save the answer)
  This is a pipeline step you run (or schedule). It is NOT a tool the agent can call.

  python -m finance.ingest --model qwen3:4b-instruct --prompt v3
  python -m finance.ingest --review          # list predictions that need a human look

Properties (the same ones a production pipeline needs):
- Incremental: only descriptions that the rules leave uncategorized AND that have no stored category.
- Idempotent: running it twice does the work once.
- Failure-tolerant: descriptions the model could not answer are left uncategorized and retried next run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from finance import store
from finance.categorize import ChatFn, categorize_description, ollama_chat
from finance.data import DEFAULT_DATA_DIR, get_connection


def categorize_new(model: str, prompt_version: str, *, chat_fn: ChatFn = ollama_chat,
                   data_dir: str | Path = DEFAULT_DATA_DIR, db_path: str | Path = store.DEFAULT_DB_PATH,
                   limit: int | None = None, verbose: bool = False) -> dict:
    """Categorize every description that needs it, save the results, and return a summary dict.

    chat_fn, data_dir and db_path are parameters so tests can pass a fake model and temporary files.
    """
    # Step 1: which descriptions does the model need to handle?
    # A connection WITHOUT categories_db uses rules only, so 'Uncategorized' here means "the
    # known-merchant rules cannot handle this one".
    con = get_connection(data_dir)
    candidates = [r[0] for r in con.execute(
        "SELECT DISTINCT raw_description FROM transactions WHERE category = 'Uncategorized' ORDER BY 1"
    ).fetchall()]   # .fetchall() is needed: in DuckDB, execute() returns the connection, not the rows

    # Step 2: skip anything already stored (by the model on an earlier run, or by you). This check is
    # what makes the job incremental and idempotent.
    stored = store.load_categories(db_path)
    done = set(stored["user"]) | set(stored["llm"])
    todo = [d for d in candidates if d not in done]
    if limit:
        todo = todo[:limit]      # handy for a quick smoke test

    # Step 3: ask the model about each remaining description and save valid answers.
    newly, failed = 0, []
    for i, desc in enumerate(todo, 1):
        outcome = categorize_description(desc, model=model, prompt_version=prompt_version, chat_fn=chat_fn)
        if outcome.category is None:
            failed.append(desc)   # not saved, so the next run tries it again
        else:
            store.save_llm_category(desc, outcome.category, model, prompt_version, db_path)
            newly += 1
        if verbose:
            print(f"[{i}/{len(todo)}] {desc[:45]:<45} -> {outcome.category}")

    return {"candidates": len(candidates), "already_categorized": len(candidates) - len(
        [d for d in candidates if d not in done]), "newly_categorized": newly, "failed": failed}


def main() -> None:
    """Command-line entry point: parse flags, run the job (or list the review queue), print a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--prompt", default="v3")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--review", action="store_true", help="list 'Other' predictions and exit")
    args = ap.parse_args()

    if args.review:
        items = store.needs_review()
        print("Nothing to review." if not items else "Predicted 'Other' (fix with store.set_user_category):")
        for d in items:
            print("  ", d)
        return

    summary = categorize_new(args.model, args.prompt, limit=args.limit, verbose=True)
    print(f"\nCandidates (not covered by rules): {summary['candidates']}")
    print(f"Already categorized: {summary['already_categorized']} | newly categorized: {summary['newly_categorized']}"
          f" | failed: {len(summary['failed'])}")
    for d in summary["failed"]:
        print("  failed:", d)
    print(f"Saved to {store.DEFAULT_DB_PATH}")


if __name__ == "__main__":
    main()
