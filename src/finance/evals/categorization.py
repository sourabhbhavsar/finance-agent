"""Score LLM categorization against labels.csv.

WHERE THIS FITS
  categorize.py (asks the model)  <-  categorization.py (this file: runs it on everything and scores it)
  Compare with ingest.py: ingest SAVES categories for real use; this file only MEASURES quality.

This is EVAL code, so it may read labels.csv. Agent code must never do that.

Usage (Ollama must be running):
  python -m finance.evals.categorization --model qwen3:4b-instruct --prompt v1
  python -m finance.evals.categorization --model qwen3:4b-instruct --prompt v2 --limit 10   # quick smoke test

How it works
- Unique raw descriptions are categorized once each (results cached in SQLite, keyed by model + prompt).
- Every transaction then inherits the prediction for its description, so accuracy is
  weighted by how often each description occurs, like real usage.
- Results are saved to evals/results/ so you can compare runs.

Caveat: the synthetic data has only a few dozen distinct descriptions, so this eval is easier
than real bank data. Treat the numbers as a way to compare prompts and models, not as a guarantee.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

from finance.categorize import ChatFn, categorize_description, ollama_chat
from finance.data import DEFAULT_DATA_DIR, PROJECT_ROOT, get_connection

# This is a true CACHE (safe to delete): it only saves model calls between eval runs.
# It is separate from data/derived/finance.sqlite, which holds real categories and your corrections.
CACHE_PATH = PROJECT_ROOT / "data" / "derived" / "predictions.sqlite"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def load_rows(con, labels_path: Path) -> list[tuple[str, str]]:
    """Return [(raw_description, true_category)] for every transaction.

    The answer key (labels.csv) is joined to the transactions through the reference id, which is the
    same value as txn_id in the view.
    """
    with open(labels_path, newline="") as f:
        labels = {r["reference_id"]: r["category"] for r in csv.DictReader(f)}
    rows = con.execute("SELECT txn_id, raw_description FROM transactions").fetchall()
    return [(desc, labels[txn_id]) for txn_id, desc in rows]


def score(predictions: dict[str, str | None], rows: list[tuple[str, str]]) -> dict:
    """Pure scoring function: predictions maps description -> category (or None if the model failed).

    "Pure" means it does no I/O and calls no model, so it is trivial to unit-test. Produces both the
    per-transaction accuracy (weighted by how often a description occurs) and the per-description
    accuracy (each distinct description counts once), plus per-category numbers and a list of mistakes.
    """
    correct = failed = 0
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # category -> [correct, total]
    mistakes: Counter = Counter()                                # (description, true, predicted) -> count
    for desc, true in rows:
        pred = predictions.get(desc)
        by_cat[true][1] += 1
        if pred is None:                          # the model never produced a valid answer
            failed += 1
            mistakes[(desc, true, None)] += 1
        elif pred == true:
            correct += 1
            by_cat[true][0] += 1
        else:
            mistakes[(desc, true, pred)] += 1
    total = len(rows)
    # Accuracy per distinct (description, true category) pair, so frequent merchants don't hide errors.
    pairs = set(rows)
    desc_correct = sum(1 for d, t in pairs if predictions.get(d) == t)
    return {
        "transactions": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "description_accuracy": round(desc_correct / len(pairs), 4) if pairs else 0.0,
        "descriptions_scored": len(pairs),
        "failed_to_answer": failed,
        "by_category": {c: {"correct": a, "total": t, "accuracy": round(a / t, 4)}
                        for c, (a, t) in sorted(by_cat.items())},
        "mistakes": [{"description": d, "true": t, "predicted": p, "count": n}
                     for (d, t, p), n in mistakes.most_common()],   # most frequent mistakes first
    }


def _open_cache(path: Path) -> sqlite3.Connection:
    """Open (and create if needed) the prediction cache. One row per (model, prompt, description)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        model TEXT, prompt TEXT, description TEXT, category TEXT, attempts INTEGER,
        PRIMARY KEY (model, prompt, description))""")
    return db


def run_eval(model: str, prompt_version: str, *, chat_fn: ChatFn = ollama_chat, limit: int | None = None,
             use_cache: bool = True, cache_path: Path = CACHE_PATH, data_dir: Path | str = DEFAULT_DATA_DIR,
             verbose: bool = False) -> dict:
    """Categorize every distinct description with one model and prompt, then score the result.

    chat_fn, cache_path and data_dir are parameters so tests can use a fake model and temporary files.
    """
    data_dir = Path(data_dir)
    con = get_connection(data_dir)
    rows = load_rows(con, data_dir / "labels.csv")
    descriptions = sorted({d for d, _ in rows})      # each distinct description is categorized once
    if limit:
        descriptions = descriptions[:limit]
        rows = [(d, t) for d, t in rows if d in set(descriptions)]

    db = _open_cache(cache_path)
    predictions: dict[str, str | None] = {}
    retries = 0
    started = time.time()
    for i, desc in enumerate(descriptions, 1):
        # Look in the cache first; only call the model on a miss.
        cached = db.execute("SELECT category, attempts FROM predictions WHERE model=? AND prompt=? AND description=?",
                            (model, prompt_version, desc)).fetchone() if use_cache else None
        if cached:
            predictions[desc], attempts = cached
        else:
            outcome = categorize_description(desc, model=model, prompt_version=prompt_version, chat_fn=chat_fn)
            predictions[desc], attempts = outcome.category, outcome.attempts
            if use_cache:
                db.execute("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?)",
                           (model, prompt_version, desc, outcome.category, attempts))
                db.commit()
        retries += attempts - 1
        if verbose:
            print(f"[{i}/{len(descriptions)}] {desc[:45]:<45} -> {predictions[desc]}")
    db.close()

    result = score(predictions, rows)
    result.update({"model": model, "prompt": prompt_version, "unique_descriptions": len(descriptions),
                   "retries": retries, "seconds": round(time.time() - started, 1)})
    return result


def main() -> None:
    """Command-line entry point: run the eval, print a summary, and save the full result as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--limit", type=int, default=None, help="only categorize the first N descriptions")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    result = run_eval(args.model, args.prompt, limit=args.limit, use_cache=not args.no_cache, verbose=True)

    print(f"\nModel {result['model']} | prompt {result['prompt']}")
    print(f"Accuracy: {result['accuracy']:.1%} over {result['transactions']} transactions "
          f"({result['unique_descriptions']} distinct descriptions)")
    print(f"Accuracy by distinct description: {result['description_accuracy']:.1%} "
          f"({result['descriptions_scored']} descriptions)")
    print(f"Failed to answer: {result['failed_to_answer']} | retries: {result['retries']} | {result['seconds']}s")
    print("\nBy true category:")
    for cat, s in result["by_category"].items():
        print(f"  {cat:<15} {s['accuracy']:>6.1%}  ({s['correct']}/{s['total']})")
    print("\nTop mistakes:")
    for m in result["mistakes"][:10]:
        print(f"  {m['count']:>3}x {m['description'][:40]:<40} true={m['true']:<14} predicted={m['predicted']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{args.model}__{args.prompt}") + ".json"   # file-safe name
    (RESULTS_DIR / name).write_text(json.dumps(result, indent=2))
    print(f"\nSaved to evals/results/{name}")


if __name__ == "__main__":
    main()
