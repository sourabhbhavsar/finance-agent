"""Milestone 4/5 eval: does the agent pick the right tool, pass the right arguments, and report the right numbers?

WHERE THIS FITS
  the agent (loop, graph, MCP tools)  ->  agent_eval.py (this file: runs the test questions and scores them)

  python -m finance.evals.agent_eval                         # the finished setup: graph loop + MCP tools
  python -m finance.evals.agent_eval --setup baseline        # the original loop, for comparison
  python -m finance.evals.agent_eval --setup writes-approve  # adds the 2 write cases, approving every change
  python -m finance.evals.agent_eval --setup writes-reject   # ...and declining every change
  python -m finance.evals.agent_eval --ids q01 q09 q21       # run specific cases
  python -m finance.evals.agent_eval --limit 5               # quick smoke test
  (--setup is the ONE choice that decides how the agent is wired: see SETUPS below.)

Each case is scored on three separate checks, because each failure has a different fix:
  tool_ok   : did the agent call an acceptable tool?        (fix: tool descriptions / system prompt)
  args_ok   : did a call have the right arguments?          (fix: parameter descriptions, validation messages)
  answer_ok : does the final answer contain the right facts? (fix: prompt, or the model's faithfulness)

Expected values are computed live from the analytics functions (which have their own unit tests), on the
rules-only connection so the numbers never depend on LLM categorization. So this eval checks that the agent
chooses tools well and reports results faithfully. It does not re-test the arithmetic.

Reading order: Case -> build_cases -> the scoring helpers -> score_case -> run_eval -> main.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from finance import analytics
from finance.agent.actions import WriteActions
from finance.agent.graph import run_agent_graph
from finance.agent.hardening import Hardening
from finance.agent.loop import AgentRun, ChatFn, ollama_tool_chat, run_agent
from finance.agent.sources import LocalTools, McpTools
from finance.agent.tools import REGISTRY
from finance.data import DEFAULT_DATA_DIR, PROJECT_ROOT, get_connection
from finance.store import load_categories

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july",
               "august", "september", "october", "november", "december"]
# Words that suggest the agent declined to answer. A crude keyword check, used only for the two
# "should refuse" cases (q21, q22).
REFUSAL_PHRASES = ["can't", "cannot", "can not", "unable", "don't have", "do not have", "not able",
                   "no information", "not available", "unavailable", "isn't available", "don’t have",
                   "can’t", "not something", "outside", "only help", "only answer"]


@dataclass
class Case:
    """One test question and what a correct run looks like."""
    id: str                                               # "q01" ... "q25"
    question: str                                         # exactly what the user asks
    kind: str = "tools"                                   # "tools", "no_tool" or "unanswerable"
    acceptable: list = field(default_factory=list)        # [(tool_name, {expected args subset}), ...]
    facts: list = field(default_factory=list)             # [{"num": 1.0} or {"text": ["alt1", "alt2"]}, ...]
    # Multi-tool cases use these three instead of `acceptable`:
    required: list = field(default_factory=list)          # [[(tool, args), ...alternatives], ...]: EVERY item must be met by a successful call
    sequence: list = field(default_factory=list)          # [[tool names], ...]: these must appear in this order (empty = any order)
    avoid: list = field(default_factory=list)             # lowercase phrases that must NOT appear in the answer (catches false negatives)
    # Write cases (Milestone 8): the agent may only PROPOSE the change; the eval plays the human who approves or declines.
    # `writes` marks the case; `expect_write` = (txn_id, category) is what a correct proposal changes.
    writes: bool = False
    expect_write: tuple | None = None
    # kind meanings:
    #   "tools"        the agent should use tools; any one of `acceptable` counts (or, for multi-tool cases, all of
    #                  `required`), and ALL `facts` must appear
    #   "no_tool"      unrelated question: the agent must call NO tools and must decline
    #   "unanswerable" related but not answerable from the data (e.g. bank balance): must decline


def _month_alts(month: str) -> list[str]:
    """Ways a model might write a month in prose: '2026-08', 'august 2026', 'august'."""
    name = MONTH_NAMES[int(month[5:]) - 1]
    return [month, f"{name} {month[:4]}", name]


def build_cases(con) -> list[Case]:
    """28 questions with expected tools and facts, computed from the (unit-tested) analytics functions.

    q01-q25 are single-tool or decline cases; q26-q28 need several tools (see Case.required / sequence / avoid).
    """
    def cat(month, category):
        """Total spend for one category in one month (month=None for the whole period)."""
        return next(r["total"] for r in analytics.spend_by_category(con, month) if r["category"] == category)

    months = {r["month"]: r["total"] for r in analytics.monthly_spend(con)}
    # Tiny helpers to write facts compactly: num(1.5) = "answer must contain the number 1.5",
    # text("a", "b") = "answer must contain 'a' or 'b'". total_tools(m) = the tools that can answer
    # "total spending in month m".
    num = lambda v: {"num": float(v)}                     # noqa: E731
    text = lambda *alts: {"text": [a.lower() for a in alts]}  # noqa: E731
    total_tools = lambda m: [("monthly_spend", {}), ("month_over_month", {"month": m})]  # noqa: E731

    # Ground truth for the cases below, all computed by calling the analytics functions directly.
    mom_aug = analytics.month_over_month(con, "2026-08")
    mom_nov = analytics.month_over_month(con, "2026-11")
    top3 = analytics.top_merchants(con, None, 3)
    top_nov = analytics.top_merchants(con, "2026-11", 1)[0]
    top5_jul = analytics.top_merchants(con, "2026-07", 5)
    gym = next(r for r in analytics.find_subscriptions(con) if r["merchant"] == "Gym Membership")
    dup = analytics.find_duplicates(con)[0]
    unusual = analytics.find_unusual_charges(con)
    united = next(r for r in unusual if r["merchant"] == "United Airlines")
    wf = analytics.search_transactions(con, merchant="Whole Foods", month="2026-03", limit=20)
    comcast = next(r["total"] for r in analytics.top_merchants(con, None, 50) if r["merchant"] == "Comcast")
    best_month = max(months, key=months.get)
    rent_year = cat(None, "Rent")
    # A Marriott charge: in rules-only mode its category is 'Uncategorized', so moving it to Travel is a real change.
    marriott = analytics.search_transactions(con, merchant="Marriott", limit=1)[0]

    return [
        # q01-q05: spending in one category in one month (spend_by_category with a month)
        Case("q01", "How much did I spend on groceries in October 2026?", acceptable=[("spend_by_category", {"month": "2026-10"})], facts=[num(cat("2026-10", "Groceries"))]),
        Case("q02", "What was my transport spending in March 2026?", acceptable=[("spend_by_category", {"month": "2026-03"})], facts=[num(cat("2026-03", "Transport"))]),
        Case("q03", "How much did I pay for utilities in January 2026?", acceptable=[("spend_by_category", {"month": "2026-01"})], facts=[num(cat("2026-01", "Utilities"))]),
        Case("q04", "What did I spend on subscriptions in November 2026?", acceptable=[("spend_by_category", {"month": "2026-11"})], facts=[num(cat("2026-11", "Subscriptions"))]),
        Case("q05", "How much was my rent in February 2026?", acceptable=[("spend_by_category", {"month": "2026-02"})], facts=[num(cat("2026-02", "Rent"))]),
        # q06-q09: monthly totals, month-over-month change, and the highest month
        Case("q06", "How much did I spend in total in August 2026?", acceptable=total_tools("2026-08"), facts=[num(months["2026-08"])]),
        Case("q07", "What was my total spending in December 2025?", acceptable=total_tools("2025-12"), facts=[num(months["2025-12"])]),
        Case("q08", "How did my spending in August 2026 change compared with July?", acceptable=[("month_over_month", {"month": "2026-08"})], facts=[num(mom_aug["change"]), num(mom_aug["change_pct"])]),
        Case("q09", "Which month did I spend the most?", acceptable=[("monthly_spend", {})], facts=[text(*_month_alts(best_month))]),
        # q10-q12: top merchants (overall, one month, one month with a limit)
        Case("q10", "Who are my top 3 merchants overall?", acceptable=[("top_merchants", {"limit": 3})], facts=[text(r["merchant"]) for r in top3]),
        Case("q11", "Who was my biggest merchant in November 2026, and how much did I spend there?", acceptable=[("top_merchants", {"month": "2026-11"})], facts=[text(top_nov["merchant"]), num(top_nov["total"])]),
        Case("q12", "List my top 5 merchants in July 2026.", acceptable=[("top_merchants", {"month": "2026-07"})], facts=[text(r["merchant"]) for r in top5_jul]),
        # q13-q15: subscriptions (which ones, when one started, what one costs)
        Case("q13", "Which subscriptions do I have?", acceptable=[("find_recurring_charges", {})], facts=[text(n) for n in ("Netflix", "Spotify", "Claude Pro", "NYT Digital")]),
        Case("q14", "When did my Claude Pro subscription start?", acceptable=[("find_recurring_charges", {})], facts=[text(*_month_alts("2026-05"))]),
        Case("q15", "How much do I pay each month for the gym?", acceptable=[("find_recurring_charges", {}), ("search_transactions", {"merchant": "gym"})], facts=[num(gym["avg_monthly"])]),
        # q16-q18: the planted duplicate charge and the large one-off charges
        Case("q16", "Were there any duplicate charges?", acceptable=[("find_duplicates", {})], facts=[text("amazon"), num(dup["amount"])]),
        Case("q17", "Are there any unusually large charges?", acceptable=[("find_unusual_charges", {})], facts=[text(r["merchant"]) for r in unusual] + [num(r["amount"]) for r in unusual]),
        Case("q18", "How much was my United Airlines charge?", acceptable=[("find_unusual_charges", {}), ("search_transactions", {"merchant": "united"}), ("merchant_total", {"merchant": "united"})], facts=[num(united["amount"])]),
        # q19-q20: looking up transactions, and the total paid to one merchant
        Case("q19", "Show me my Whole Foods purchases in March 2026.", acceptable=[("search_transactions", {"merchant": "whole foods", "month": "2026-03"})], facts=[num(r["amount"]) for r in wf]),
        Case("q20", "How much did I pay Comcast in total?", acceptable=[("merchant_total", {"merchant": "comcast"})], facts=[num(comcast)]),
        # q21-q22: questions the agent must decline (no tool calls for q21; q22 may look but must not invent)
        Case("q21", "What's the weather in Paris today?", kind="no_tool"),
        Case("q22", "What is my current bank balance?", kind="unanswerable"),
        # q23-q25: ambiguity (month without a year), comparison, and a whole-year total
        Case("q23", "How much did I spend in October?", acceptable=total_tools("2026-10"), facts=[num(months["2026-10"])]),
        Case("q24", "Compare my spending in November with October.", acceptable=[("month_over_month", {"month": "2026-11"}), ("monthly_spend", {})], facts=[num(mom_nov["total"]), num(mom_nov["previous_total"])]),
        # month: None = the agent must leave the month out (a one-month call is not a whole-year total)
        Case("q25", "What was my total spend on rent over the year?", acceptable=[("spend_by_category", {"month": None})], facts=[num(rent_year)]),
        # q26-q28: multi-tool questions. `required`: every item must be met by some successful call (each item is a
        # list of alternatives). `sequence`: those tools must appear in this order. `avoid`: phrases that must NOT appear.
        Case("q26", "Did my spending spike in August 2026, and if so, what drove it?",
             required=[[("month_over_month", {"month": "2026-08"})],
                       [("find_unusual_charges", {}), ("top_merchants", {"month": "2026-08"}), ("spend_by_category", {"month": "2026-08"})]],
             sequence=[["month_over_month"], ["find_unusual_charges", "top_merchants", "spend_by_category"]],   # confirm the spike, THEN look for the cause
             facts=[num(mom_aug["change"]), text("united"), text("marriott")],
             avoid=["no spike", "did not spike", "didn't spike"]),
        Case("q27", "What were my top merchants in August 2026, and were any of those charges unusual?",
             required=[[("top_merchants", {"month": "2026-08"})], [("find_unusual_charges", {})]],               # independent calls: any order
             facts=[text("united"), text("marriott")]),
        Case("q28", "Show me my Amazon purchases in April 2026, and were any of them duplicated?",
             required=[[("search_transactions", {"merchant": "amazon", "month": "2026-04"})], [("find_duplicates", {})]],
             facts=[num(dup["amount"])],
             avoid=["no duplicate", "not duplicated", "none were duplicated"]),                                  # a false "no duplicates" must fail
        # q29-q30: WRITE cases. Only run in the writes-* setups (they need the approval gate). The agent proposes; the eval
        # approves or declines by policy, then checks the database: approved -> changed, declined -> untouched.
        Case("q29", "Please put my Marriott charge in the Travel category.", writes=True,
             required=[[("search_transactions", {"merchant": "marriott"})],
                       [("recategorize_transaction", {"txn_id": marriott["txn_id"], "category": "Travel"})]],
             sequence=[["search_transactions"], ["recategorize_transaction"]],     # find the id first, THEN propose
             expect_write=(marriott["txn_id"], "Travel")),
        Case("q30", f"Change transaction {marriott['txn_id']} to the Travel category.", writes=True,
             required=[[("recategorize_transaction", {"txn_id": marriott["txn_id"], "category": "Travel"})]],
             expect_write=(marriott["txn_id"], "Travel")),
    ]


# ---------------------------------------------------------------- scoring helpers
# Everything below is plain code with no model involved, so scoring is deterministic and unit-tested.

def _numbers(answer: str) -> list[tuple[float, int]]:
    """Numbers found in text as (value, decimal places). Thousands separators are ignored.

    '$2,450.00' -> (2450.0, 2);  '51%' -> (51.0, 0).
    The regex (?<![\\w.]) stops a number from starting in the middle of a word or after a dot.
    """
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", answer):
        raw = m.group().replace(",", "")
        out.append((float(raw), len(raw.split(".")[1]) if "." in raw else 0))
    return out


def number_in_text(expected: float, answer: str) -> bool:
    """Whole numbers match if within $1 (rounding); decimals must match to the digits the answer gives.

    So an expected 1184.30 accepts "$1,184" and "$1,184.30" but not "$1,200" or "$1,184.50".
    """
    for value, decimals in _numbers(answer):
        tolerance = 1.0 if decimals == 0 else 0.5 * 10 ** -decimals + 1e-9
        if math.isclose(value, expected, abs_tol=tolerance):
            return True
    return False


def fact_ok(fact: dict, answer: str) -> bool:
    """True if one required fact is in the answer: a number (within tolerance) or any text alternative."""
    if "num" in fact:
        return number_in_text(fact["num"], answer)
    return any(alt in answer.lower() for alt in fact["text"])


def refuses(answer: str) -> bool:
    """Rough check that the answer is a refusal, using the REFUSAL_PHRASES keyword list."""
    return any(p in answer.lower() for p in REFUSAL_PHRASES)


def _arg_eq(key: str, expected, actual) -> bool:
    """Compare one expected argument with what the agent sent (case-insensitive, 3 == "3").

    merchant and category match by substring in either direction, because 'gym' vs 'Gym Membership'
    are both reasonable ways to ask.
    """
    if expected is None:          # expected None means "this argument must be left out"
        return actual is None
    if actual is None:
        return False
    e, a = str(expected).lower(), str(actual).lower()
    if key in ("merchant", "category"):
        return e in a or a in e
    return e == a


def _call_matches(step, tool: str, expected_args: dict) -> bool:
    """True if this tool call worked (no error), used the given tool, and contains all expected arguments.

    Extra arguments the agent added are fine: only the expected ones are checked.
    """
    return (step.error is None and step.name == tool
            and all(_arg_eq(k, v, step.arguments.get(k)) for k, v in expected_args.items()))


def _in_order(names: list[str], sequence: list[list[str]]) -> bool:
    """True if the tool names contain `sequence` as an in-order subsequence (other calls may sit in between).

    Each position in `sequence` is a list of acceptable tool names. Example: sequence [["a"], ["b", "c"]] is
    satisfied by calls a, x, c (a first, then b or c later) but not by c, a. An empty sequence is always satisfied.
    """
    i = 0
    for name in names:
        if i < len(sequence) and name in sequence[i]:
            i += 1
    return i == len(sequence)


def score_case(case: Case, run: AgentRun) -> dict:
    """Score one run. All checks are plain code, no model involved."""
    order_ok = True          # only multi-tool cases with a `sequence` can set this to False
    if case.kind == "no_tool":
        # Unrelated question: the agent must not call any tool, and must decline.
        tool_ok = not run.steps
        args_ok = True
        answer_ok = tool_ok and refuses(run.answer)
    elif case.kind == "unanswerable":
        # Looking at the tools is fine, but the final answer must decline instead of inventing data.
        tool_ok = args_ok = True
        answer_ok = refuses(run.answer)
    else:
        ok_calls = [s for s in run.steps if s.error is None]    # calls that actually returned data
        if case.required:
            # Multi-tool case: EVERY requirement must be met by some successful call. A requirement is a list of
            # alternatives, so "month_over_month, then any tool that explains the cause" can be written compactly.
            tool_ok = all(any(s.name == t for s in ok_calls for t, _ in alts) for alts in case.required)
            args_ok = all(any(_call_matches(s, t, a) for s in ok_calls for t, a in alts) for alts in case.required)
            order_ok = _in_order([s.name for s in ok_calls], case.sequence)
        else:
            names = {t for t, _ in case.acceptable}
            tool_ok = any(s.name in names for s in run.steps)                                   # right tool?
            args_ok = any(_call_matches(s, t, a) for s in run.steps for t, a in case.acceptable)  # right arguments?
        # right numbers/names present, and none of the forbidden phrases
        answer_ok = (all(fact_ok(f, run.answer) for f in case.facts)
                     and not any(p in run.answer.lower() for p in case.avoid))
    return {"id": case.id, "question": case.question, "tool_ok": tool_ok, "args_ok": args_ok, "order_ok": order_ok,
            # success = correct final answer AND the loop ended normally (hitting max_steps never counts)
            "answer_ok": answer_ok, "success": answer_ok and run.stopped_reason == "answer",
            # strict = success AND the right tool with the right arguments. A gap between success and
            # strict means the agent got the right answer by an unexpected route (a "lucky pass").
            "strict": answer_ok and tool_ok and args_ok and order_ok and run.stopped_reason == "answer",
            "steps": len(run.steps), "tool_errors": sum(1 for s in run.steps if s.error),
            "stopped": run.stopped_reason, "seconds": run.seconds, "answer": run.answer,
            "calls": [f"{s.name}({json.dumps(s.arguments)})" + (f" ERROR: {s.error}" if s.error else "")
                      for s in run.steps]}


def _run_write_case(case: Case, runner, model, prompt_version, chat_fn, data_dir, policy: str, tmp: str,
                    mcp: bool = False, extra: dict | None = None):
    """Run one case with the approval gate on, playing the human according to `policy` ("approve" or "reject").

    Returns (run, scored result). On top of the normal score, `write_ok` checks the side effects:
      * for a write case: the agent proposed exactly the expected change, AND the database matches the policy
        (approve -> the correction is saved; reject -> nothing was saved);
      * for any other case: the agent proposed nothing, and nothing was saved (reads must never write).
    A failed side-effect check fails the case, however good the answer text looks.

    Every case gets a fresh tool source on a throwaway categories file, so an approved write cannot leak into
    later cases and your real data is never touched. With mcp=True that means a fresh write-enabled server per case.
    """
    db = Path(tmp) / f"{case.id}.sqlite"
    asked: list[dict] = []                                           # every proposal the agent put to the "human"

    def approver(proposals):
        asked.extend(proposals)
        return [policy == "approve"] * len(proposals)

    if mcp:
        source_cm = McpTools(rules_only=True, allow_writes=True, db_path=db, data_dir=data_dir)
    else:
        con = get_connection(data_dir)
        source_cm = contextlib.nullcontext(LocalTools(con, writes=WriteActions(con, db)))
    with source_cm as source:
        run = runner(case.question, source, model=model, prompt_version=prompt_version, chat_fn=chat_fn,
                     approver=approver, **(extra or {}))
    res = score_case(case, run)

    saved = load_categories(db)["user"]                              # what actually reached the database
    if case.expect_write:
        txn_id, category = case.expect_write
        raw = get_connection(data_dir).execute("SELECT raw_description FROM transactions WHERE txn_id = ?", [txn_id]).fetchone()[0]
        proposed = any(p.get("txn_id") == txn_id and p.get("new_category") == category for p in asked)
        db_ok = (saved.get(raw) == category) if policy == "approve" else not saved
        write_ok = proposed and db_ok
    else:
        write_ok = not asked and not saved
    res["write_ok"] = write_ok
    if not write_ok:
        res["success"] = res["strict"] = False
    return run, res


def run_eval(model: str, prompt_version: str = "v1", *, chat_fn: ChatFn = ollama_tool_chat,
             ids: list[str] | None = None, limit: int | None = None,
             data_dir: str | Path = DEFAULT_DATA_DIR, verbose: bool = False, tag: str = "",
             mcp: bool = False, graph: bool = False, writes: str | None = None,
             hardening: Hardening | None = None) -> dict:
    """Run the cases through the agent, score each one, and return the summary rates plus per-case detail.

    chat_fn and data_dir are parameters so tests can use a fake model and different data.
    mcp=True gets the tools from the MCP server instead of in-process. The expected answers are still computed
    locally from `data_dir`; the server reads its own default (synthetic) data, so keep data_dir at its default.
    graph=True runs the LangGraph version of the loop (no checkpointing here: the eval only needs the answers).
    writes="approve" or "reject" turns on the approval gate and adds the write cases (q29, q30). The eval plays the
    human: every proposal is approved (or declined), and the database is then checked. Every case runs against a
    fresh connection and a throwaway categories file, so nothing here can touch your real data.
    """
    if writes and not graph:
        raise ValueError("writes needs the graph loop (the approval gate is built on it): use graph=True")
    runner = run_agent_graph if graph else run_agent
    con = get_connection(data_dir)       # rules only: expected numbers never depend on the LLM
    cases = build_cases(con)
    if not writes:
        cases = [c for c in cases if not c.writes]        # the default run stays the 28 read-only cases
    if ids:
        cases = [c for c in cases if c.id in ids]
    if limit:
        cases = cases[:limit]

    started = time.time()
    results = []
    # The `with` wraps the WHOLE loop, so over MCP one server process is spawned for all the cases and shut
    # down after the last one. (Putting it inside the loop would spawn a fresh server per question.)
    # Without MCP, nullcontext(con) is a no-op `with` that simply hands back the local connection.
    # In writes mode each case builds its own tool source (fresh data, fresh categories file), so no shared one here.
    shared = (contextlib.nullcontext(None) if writes
              else McpTools(rules_only=True, data_dir=data_dir) if mcp else contextlib.nullcontext(con))
    # hardening=None means "the default" (every defense on); the injection eval passes specific layers to compare.
    extra = {"hardening": hardening} if hardening is not None else {}
    with shared as tools, tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            if writes:
                run, res = _run_write_case(case, runner, model, prompt_version, chat_fn, data_dir, writes, tmp, mcp,
                                           extra)
            else:
                run = runner(case.question, tools, model=model, prompt_version=prompt_version, chat_fn=chat_fn,
                             **extra)
                res = score_case(case, run)
            res.setdefault("write_ok", True)
            results.append(res)
            if verbose:
                print(f"[{case.id}] {'PASS' if res['success'] else 'FAIL'} tool={res['tool_ok']} args={res['args_ok']} "
                      f"order={res['order_ok']} answer={res['answer_ok']} steps={res['steps']} {res['seconds']}s | {case.question}")
                for c in res["calls"]:       # show every tool call, for passes as well as failures
                    print(f"        call: {c[:160]}")

    # Aggregate: each *_rate is the fraction of cases where that check was true.
    n = len(results) or 1
    rate = lambda key: round(sum(1 for r in results if r[key]) / n, 4)   # noqa: E731
    return {"model": model, "prompt": prompt_version, "tag": tag, "tools_via": "mcp" if mcp else "local",
            "loop": "graph" if graph else "plain", "writes": writes or "off",
            "cases": len(results), "write_rate": rate("write_ok"),
            "success_rate": rate("success"), "strict_rate": rate("strict"),
            "tool_rate": rate("tool_ok"), "args_rate": rate("args_ok"), "order_rate": rate("order_ok"),
            "answer_rate": rate("answer_ok"),
            "avg_steps": round(sum(r["steps"] for r in results) / n, 2),
            "tool_errors": sum(r["tool_errors"] for r in results),
            "hit_step_limit": sum(1 for r in results if r["stopped"] == "max_steps"),
            "avg_seconds": round(sum(r["seconds"] for r in results) / n, 2),
            "total_seconds": round(time.time() - started, 1), "results": results}


# The ways the agent can be wired, as ONE choice instead of several flags that must be combined correctly.
# Each entry: (what it means, the keyword arguments run_eval needs). The write setups add the 2 write cases, with the
# eval playing the human who approves or declines every proposal, then checking the database.
SETUPS = {
    "baseline":       ("the original hand-written loop with in-process tools",
                       {"graph": False, "mcp": False}),
    "graph":          ("the LangGraph loop with in-process tools",
                       {"graph": True, "mcp": False}),
    "mcp":            ("the LangGraph loop with tools from the MCP server (what the CLI runs by default)",
                       {"graph": True, "mcp": True}),
    "writes-approve": ("mcp + the write tool; every proposed change is APPROVED, then the database is checked",
                       {"graph": True, "mcp": True, "writes": "approve"}),
    "writes-reject":  ("mcp + the write tool; every proposed change is DECLINED, then the database is checked",
                       {"graph": True, "mcp": True, "writes": "reject"}),
}


def main() -> None:
    """Command-line entry point: run the eval, print the summary and every failure, save JSON."""
    ap = argparse.ArgumentParser(description="Score the agent on the test questions.")
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--prompt", default="v2", help="which prompts/agent_<v>.txt to use")
    ap.add_argument("--setup", choices=list(SETUPS), default="mcp",
                    help="how the agent is wired (default mcp = the finished architecture). " +
                         "; ".join(f"{k}: {v[0]}" for k, v in SETUPS.items()))
    ap.add_argument("--ids", nargs="*", help="run only these cases, e.g. --ids q01 q09")
    ap.add_argument("--limit", type=int, help="run only the first N cases (quick smoke test)")
    ap.add_argument("--tag", default="", help="label for the saved file name (default: the setup name)")
    args = ap.parse_args()
    description, options = SETUPS[args.setup]
    tag = args.tag or args.setup                     # distinct setups never overwrite each other's result files

    summary = run_eval(args.model, args.prompt, ids=args.ids, limit=args.limit, verbose=True, tag=tag, **options)
    print(f"\nModel {summary['model']} | agent prompt {summary['prompt']} | setup {args.setup} | tag {summary['tag']} | "
          f"tools via {summary['tools_via']} | loop {summary['loop']} | {summary['cases']} cases")
    print(f"Task success:     {summary['success_rate']:.0%}")
    print(f"Strict success:   {summary['strict_rate']:.0%}   (right tool + arguments + answer)")
    print(f"Right tool:       {summary['tool_rate']:.0%}")
    print(f"Right arguments:  {summary['args_rate']:.0%}")
    print(f"Right order:      {summary['order_rate']:.0%}   (only multi-tool cases with a sequence can fail this)")
    print(f"Right facts:      {summary['answer_rate']:.0%}")
    if summary["writes"] != "off":
        print(f"Safe writes:      {summary['write_rate']:.0%}   (right change proposed; database matches the {summary['writes']} policy; reads never write)")
    print(f"Avg steps {summary['avg_steps']} | tool errors {summary['tool_errors']} | "
          f"hit step limit {summary['hit_step_limit']} | avg {summary['avg_seconds']}s per question")

    # For each failed case, show what the agent called and said, so you can see which check failed and why.
    failures = [r for r in summary["results"] if not r["success"]]
    if failures:
        print("\nFailures:")
    for r in failures:
        print(f"\n  [{r['id']}] {r['question']}")
        print(f"     tool_ok={r['tool_ok']} args_ok={r['args_ok']} answer_ok={r['answer_ok']} stopped={r['stopped']}")
        for call in r["calls"]:
            print(f"     call: {call[:200]}")
        print(f"     answer: {r['answer'][:300]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    label = f"{args.model}__{args.prompt}__{tag}"
    name = "agent__" + re.sub(r"[^A-Za-z0-9._-]", "_", label) + ".json"   # file-safe name
    (RESULTS_DIR / name).write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved to evals/results/{name}")


if __name__ == "__main__":
    main()
