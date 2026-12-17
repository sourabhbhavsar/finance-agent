"""The command line: with no flags it runs the finished setup, and the few flags that remain do what they say.

The model is a script and the categories/checkpoint files are temporary, so nothing here touches your real data.
"""
import inspect
import sys
import types

import pytest

from finance.agent import cli
from finance.agent.actions import WRITE_TOOL
from finance.data import DEFAULT_DATA_DIR, get_connection
from finance.evals import agent_eval
from finance.store import load_categories


def call(name, **args):
    return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}


def say(text):
    return {"content": text, "tool_calls": []}


def scripted(*replies):
    it = iter(replies)

    def chat(model, messages, tools):
        chat.tool_names.append([t["function"]["name"] for t in tools])
        return next(it)
    chat.tool_names = []
    return chat


@pytest.fixture
def run_cli(monkeypatch, tmp_path, capsys):
    """Run cli.main() with a scripted model, temp files, and rules-only data. Returns the printed output."""
    db = tmp_path / "cats.sqlite"
    monkeypatch.setattr(cli, "DEFAULT_DB_PATH", db)
    monkeypatch.setenv("FINANCE_CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    monkeypatch.setenv("FINANCE_RULES_ONLY", "1")
    monkeypatch.delenv("FINANCE_PROMPT", raising=False)

    originals = {name: getattr(cli, name) for name in ("run_agent_graph", "resume_agent_graph")}

    def go(argv, chat, *, tty=False, answers=()):
        for name, real in originals.items():                             # inject the scripted model into the REAL functions
            monkeypatch.setattr(cli, name, lambda *a, _real=real, **k: _real(*a, chat_fn=chat, **k))
        monkeypatch.setattr(sys, "argv", ["finance.agent", *argv])
        monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: tty))
        replies = iter(answers)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))
        cli.main()
        return capsys.readouterr().out
    go.db = db
    return go


@pytest.fixture(scope="module")
def marriott():
    return get_connection(DEFAULT_DATA_DIR).execute(
        "SELECT txn_id FROM transactions WHERE merchant = 'Marriott' LIMIT 1").fetchone()[0]


def thread_of(out):
    return out.split("thread ")[-1].split("]")[0].strip()


def test_no_flags_runs_the_finished_setup_and_answers(run_cli):
    out = run_cli(["How much did I spend?"], scripted(call("monthly_spend"), say("About $4,000 a month.")))
    assert "step 1: monthly_spend" in out and "About $4,000 a month." in out and "[answer |" in out and "thread " in out


def test_the_write_tool_is_offered_by_default_and_hidden_with_read_only(run_cli):
    on, off = scripted(say("hi")), scripted(say("hi"))
    run_cli(["hello"], on)
    assert WRITE_TOOL in on.tool_names[0]
    run_cli(["hello", "--read-only"], off)
    assert WRITE_TOOL not in off.tool_names[0]


def test_a_write_asks_on_the_terminal_and_applies_only_after_yes(run_cli, marriott):
    chat = scripted(call(WRITE_TOOL, txn_id=marriott, category="Travel"), say("Done, it is Travel now."))
    out = run_cli(["Put my Marriott charge in Travel"], chat, tty=True, answers=["y"])
    assert "category    : Uncategorized  ->  Travel" in out and "Done, it is Travel now." in out
    assert load_categories(run_cli.db)["user"]


def test_answering_no_changes_nothing(run_cli, marriott):
    chat = scripted(call(WRITE_TOOL, txn_id=marriott, category="Travel"), say("Left it alone."))
    out = run_cli(["Put my Marriott charge in Travel"], chat, tty=True, answers=["n"])
    assert "declined" in out and not run_cli.db.exists()


def test_without_a_terminal_a_write_pauses_and_resume_finishes_it(run_cli, marriott):
    out = run_cli(["Put my Marriott charge in Travel"], scripted(call(WRITE_TOOL, txn_id=marriott, category="Travel")), tty=False)
    assert "Paused" in out and "--resume" in out and not run_cli.db.exists()        # nobody was asked, nothing changed
    out = run_cli(["--resume", thread_of(out)], scripted(say("All set.")), tty=True, answers=["y"])
    assert "All set." in out and load_categories(run_cli.db)["user"]


def test_local_runs_the_tools_inside_the_process(run_cli):
    out = run_cli(["hello", "--local"], scripted(call("monthly_spend"), say("ok")))
    assert "step 1: monthly_spend" in out


def test_verbose_shows_the_checkpoints(run_cli):
    out = run_cli(["hello", "--verbose"], scripted(say("hi")))
    assert "checkpoints saved" in out and "checkpoint 0:" in out


def test_a_question_or_resume_is_required(run_cli):
    with pytest.raises(SystemExit):
        run_cli([], scripted())


# ------------------------------------------------------------------ the eval's one-choice setups
def test_every_eval_setup_maps_to_valid_run_eval_options():
    params = set(inspect.signature(agent_eval.run_eval).parameters)
    assert set(agent_eval.SETUPS) == {"baseline", "graph", "mcp", "writes-approve", "writes-reject"}
    for name, (description, options) in agent_eval.SETUPS.items():
        assert description and set(options) <= params, name
        if "writes" in options:
            assert options["graph"] and options["mcp"]                     # the write setups use the finished architecture
