"""Ingestion and storage tests. A fake model is used, so Ollama does not need to be running."""
import json
from pathlib import Path

import pytest

from finance import analytics, store
from finance.data import DEFAULT_DATA_DIR, get_connection
from finance.ingest import categorize_new

DATA = Path(DEFAULT_DATA_DIR)


def always(category):
    calls = []

    def chat(model, messages, schema):
        calls.append(1)
        return json.dumps({"category": category})

    chat.calls = calls
    return chat


def uncategorized_descriptions():
    con = get_connection(DATA)
    return [r[0] for r in con.execute(
        "SELECT DISTINCT raw_description FROM transactions WHERE category='Uncategorized' ORDER BY 1"
    ).fetchall()]


def test_ingest_categorizes_only_what_rules_miss(tmp_path):
    db = tmp_path / "f.sqlite"
    chat = always("Dining")
    summary = categorize_new("fake", "v3", chat_fn=chat, db_path=db)
    expected = uncategorized_descriptions()
    assert summary["newly_categorized"] == len(expected) > 0
    assert len(chat.calls) == len(expected)
    assert summary["failed"] == []


def test_ingest_is_idempotent(tmp_path):
    db = tmp_path / "f.sqlite"
    categorize_new("fake", "v3", chat_fn=always("Dining"), db_path=db)
    second = always("Dining")
    summary = categorize_new("fake", "v3", chat_fn=second, db_path=db)
    assert summary["newly_categorized"] == 0 and second.calls == []


def test_failed_descriptions_are_left_for_next_run(tmp_path):
    db = tmp_path / "f.sqlite"
    summary = categorize_new("fake", "v3", chat_fn=lambda m, msgs, s: "not json", db_path=db, limit=3)
    assert len(summary["failed"]) == 3 and summary["newly_categorized"] == 0
    assert store.load_categories(db)["llm"] == {}


def test_view_uses_stored_llm_categories(tmp_path):
    db = tmp_path / "f.sqlite"
    assert get_connection(DATA).execute(
        "SELECT COUNT(*) FROM transactions WHERE category='Uncategorized'").fetchone()[0] > 0
    categorize_new("fake", "v3", chat_fn=always("Dining"), db_path=db)
    con = get_connection(DATA, categories_db=db)
    assert con.execute("SELECT COUNT(*) FROM transactions WHERE category='Uncategorized'").fetchone()[0] == 0
    assert any(r["category"] == "Dining" for r in analytics.spend_by_category(con))


def test_default_connection_ignores_stored_categories(tmp_path):
    # tests and analytics stay deterministic unless a categories db is passed explicitly
    db = tmp_path / "f.sqlite"
    categorize_new("fake", "v3", chat_fn=always("Dining"), db_path=db)
    assert get_connection(DATA).execute(
        "SELECT COUNT(*) FROM transactions WHERE category='Uncategorized'").fetchone()[0] > 0


def test_rule_beats_llm(tmp_path):
    db = tmp_path / "f.sqlite"
    store.save_llm_category("PGANDE WEB ONLINE", "Other", "fake", "v3", db)
    con = get_connection(DATA, categories_db=db)
    cats = {r[0] for r in con.execute(
        "SELECT DISTINCT category FROM transactions WHERE raw_description='PGANDE WEB ONLINE'").fetchall()}
    assert cats == {"Utilities"}


def test_user_correction_beats_everything(tmp_path):
    db = tmp_path / "f.sqlite"
    desc = uncategorized_descriptions()[0]
    store.save_llm_category(desc, "Dining", "fake", "v3", db)
    store.set_user_category(desc, "Health", db)
    store.save_llm_category(desc, "Shopping", "fake", "v3", db)      # must NOT overwrite the correction
    con = get_connection(DATA, categories_db=db)
    assert {r[0] for r in con.execute(
        "SELECT DISTINCT category FROM transactions WHERE raw_description=?", [desc]).fetchall()} == {"Health"}
    assert store.load_categories(db)["user"][desc] == "Health"


def test_user_correction_overrides_a_rule(tmp_path):
    db = tmp_path / "f.sqlite"
    store.set_user_category("COMCAST CABLE COMM", "Subscriptions", db)
    con = get_connection(DATA, categories_db=db)
    assert {r[0] for r in con.execute(
        "SELECT DISTINCT category FROM transactions WHERE raw_description='COMCAST CABLE COMM'").fetchall()} == {"Subscriptions"}


def test_invalid_category_rejected(tmp_path):
    with pytest.raises(ValueError):
        store.set_user_category("x", "Food", tmp_path / "f.sqlite")
    with pytest.raises(ValueError):
        store.save_llm_category("x", "Food", "m", "v1", tmp_path / "f.sqlite")


def test_needs_review_lists_other_predictions(tmp_path):
    db = tmp_path / "f.sqlite"
    store.save_llm_category("MYSTERY CHARGE", "Other", "fake", "v3", db)
    store.save_llm_category("CHIPOTLE X", "Dining", "fake", "v3", db)
    assert store.needs_review(db) == ["MYSTERY CHARGE"]
    store.set_user_category("MYSTERY CHARGE", "Health", db)
    assert store.needs_review(db) == []
