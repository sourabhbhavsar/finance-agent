"""Tests use a fake chat function, so Ollama does not need to be running."""
import json

import pytest

from finance.categorize import CATEGORIES, categorize_description, load_prompt
from finance.evals.categorization import load_rows, run_eval, score
from finance.data import DEFAULT_DATA_DIR, get_connection
from pathlib import Path


def fake_chat(replies):
    """Return a chat_fn that yields the given replies in order and records the calls."""
    calls = []
    it = iter(replies)

    def chat(model, messages, schema):
        calls.append(list(messages))
        return next(it)

    chat.calls = calls
    return chat


def reply(category):
    return json.dumps({"category": category})


def test_valid_reply_first_try():
    chat = fake_chat([reply("Dining")])
    out = categorize_description("CHIPOTLE 2371", model="m", chat_fn=chat)
    assert (out.category, out.attempts, out.error) == ("Dining", 1, None)


def test_invalid_category_is_retried_with_feedback():
    chat = fake_chat([reply("Food"), reply("Dining")])
    out = categorize_description("CHIPOTLE 2371", model="m", chat_fn=chat)
    assert out.category == "Dining" and out.attempts == 2
    # the retry must show the model what was wrong
    assert "invalid" in chat.calls[1][-1]["content"].lower()


def test_non_json_reply_is_handled():
    chat = fake_chat(["Sure! It's Dining.", reply("Dining")])
    assert categorize_description("x", model="m", chat_fn=chat).category == "Dining"


def test_gives_up_after_max_retries():
    chat = fake_chat(["nope"] * 3)
    out = categorize_description("x", model="m", chat_fn=chat, max_retries=2)
    assert out.category is None and out.attempts == 3 and out.error


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_prompts_render_with_all_categories(version):
    text = load_prompt(version)
    assert "{categories}" not in text
    assert all(c in text for c in CATEGORIES)


def test_missing_prompt_file():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")


def test_score_math():
    rows = [("A", "Dining"), ("A", "Dining"), ("B", "Travel"), ("C", "Rent")]
    preds = {"A": "Dining", "B": "Shopping", "C": None}
    s = score(preds, rows)
    assert s["transactions"] == 4
    assert s["accuracy"] == 0.5                       # 2 of 4 correct
    assert s["descriptions_scored"] == 3              # A, B, C
    assert s["description_accuracy"] == pytest.approx(1 / 3, abs=1e-4)   # only A is right
    assert s["failed_to_answer"] == 1
    assert s["by_category"]["Dining"] == {"correct": 2, "total": 2, "accuracy": 1.0}
    assert s["mistakes"][0]["description"] in {"B", "C"}


def test_run_eval_end_to_end_with_fake_model(tmp_path):
    data = Path(DEFAULT_DATA_DIR)
    chat = fake_chat([reply("Dining")] * 1000)       # a "model" that always says Dining
    result = run_eval("fake", "v1", chat_fn=chat, cache_path=tmp_path / "c.sqlite", data_dir=data)
    rows = load_rows(get_connection(data), data / "labels.csv")
    expected = sum(1 for _, t in rows if t == "Dining") / len(rows)
    assert result["accuracy"] == pytest.approx(expected, abs=1e-4)
    assert result["failed_to_answer"] == 0


def test_cache_avoids_second_model_call(tmp_path):
    data = Path(DEFAULT_DATA_DIR)
    cache = tmp_path / "c.sqlite"
    first = fake_chat([reply("Dining")] * 1000)
    run_eval("fake", "v1", chat_fn=first, cache_path=cache, data_dir=data, limit=5)
    second = fake_chat([])                            # would raise StopIteration if called
    run_eval("fake", "v1", chat_fn=second, cache_path=cache, data_dir=data, limit=5)
    assert second.calls == []
