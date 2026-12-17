"""Milestone 4: the tools the agent can call.

WHERE THIS FITS
  analytics.py (the real functions)  ->  tools.py (this file: wraps them as tools)  ->  loop.py (lets the model call them)

Each tool = a name + a description the model reads + a Pydantic model for its arguments + the real function.
The model never sees the Python code. It sees only the name, description and parameter schema, so the
description is the most important text in this file: it is how the model decides WHICH tool to call.

execute_tool() is the boundary between untrusted model output and your code: it validates the arguments
and turns every failure into an error message the model can read and act on.

Later (Milestone 6) the same functions become an MCP server. Only how they are exposed changes.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from finance import analytics


class _Args(BaseModel):
    """Base class for every tool's argument model."""
    model_config = ConfigDict(extra="forbid")   # unknown arguments are an error, not silently ignored


# Reused in several descriptions so the model sees the same format hint everywhere.
MONTH_HELP = "Month as YYYY-MM, for example 2026-10."
# For OPTIONAL month parameters. Small models tend to fill optional parameters with a plausible value (an eval
# showed "over the year" turning into month=2025-12), so the text says outright when NOT to set it.
OPTIONAL_MONTH_HELP = (MONTH_HELP + " Set this ONLY if the user named a specific month. "
                       "Otherwise leave it out to cover the whole period.")


# ---- One argument model per tool -------------------------------------------------------------------
# The `description=` text in each Field is sent to the model as part of the tool schema. Defaults
# (None, 5, 20, ...) mean the model may leave that argument out.
# ge/le = "greater or equal"/"less or equal": Pydantic rejects out-of-range values before our code runs.

class SpendByCategoryArgs(_Args):
    month: str | None = Field(None, description=OPTIONAL_MONTH_HELP)


class TopMerchantsArgs(_Args):
    month: str | None = Field(None, description=OPTIONAL_MONTH_HELP)
    limit: int = Field(5, ge=1, le=50, description="How many merchants to return (1-50).")


class NoArgs(_Args):
    """For tools that take no parameters (monthly_spend, find_recurring_charges, find_duplicates)."""


class MonthOverMonthArgs(_Args):
    month: str = Field(description=MONTH_HELP)   # no default = required


class SearchTransactionsArgs(_Args):
    merchant: str | None = Field(None, description="Part of a merchant name, for example 'whole foods'.")
    category: str | None = Field(None, description="Category name, for example 'Groceries'.")
    month: str | None = Field(None, description=OPTIONAL_MONTH_HELP)
    min_amount: float | None = Field(None, description="Only charges of at least this many dollars.")
    max_amount: float | None = Field(None, description="Only charges of at most this many dollars.")
    limit: int = Field(20, ge=1, le=50, description="Maximum rows to return (1-50).")


class MerchantTotalArgs(_Args):
    merchant: str = Field(min_length=1, description="Part of a merchant name, for example 'comcast'. Required.")
    month: str | None = Field(None, description=OPTIONAL_MONTH_HELP)


class UnusualChargesArgs(_Args):
    min_amount: float = Field(300.0, description="Only consider charges of at least this many dollars.")
    factor: float = Field(3.0, description="Flag charges larger than this multiple of the merchant's typical charge.")


@dataclass
class Tool:
    """Everything the agent needs to know about one tool."""
    name: str                       # what the model writes to call it
    description: str                # what the model reads to decide whether to call it
    args_model: type[BaseModel]     # validates (and describes) the arguments
    fn: Callable[[Any, Any], Any]   # (duckdb connection, validated args) -> JSON-friendly result


# ---- The tool list ---------------------------------------------------------------------------------
# Each `fn` is a one-line adapter: it takes the connection and the validated arguments object and calls
# the matching analytics function. Adding a tool = add an argument model above and one entry here.
TOOLS: list[Tool] = [
    Tool("spend_by_category",
         "Total spending per category (net of refunds), largest first. Categories include Groceries, Transport, "
         "Utilities, Subscriptions, Rent, Dining, Shopping, Health, Entertainment and Travel. Use it for any "
         "question about how much was spent on a category (including Subscriptions), overall or in one month. "
         "Optionally limit to one month. Returns a list of {category, total}.",
         SpendByCategoryArgs, lambda con, a: analytics.spend_by_category(con, a.month)),
    Tool("top_merchants",
         "Ranks merchants by total spending, with transaction counts. Use it for 'where do I spend the most' or "
         "'top merchants'. For the total paid to one specific merchant, use merchant_total instead. "
         "Optionally limit to one month.",
         TopMerchantsArgs, lambda con, a: analytics.top_merchants(con, a.month, a.limit)),
    Tool("merchant_total",
         "Total paid to one specific merchant (net of refunds), with the number of charges and the first and last "
         "date. Use it for questions like 'how much did I pay Comcast' or 'how much have I spent at Starbucks'. "
         "The merchant parameter is required; optionally limit to one month. Returns one row per matching merchant.",
         MerchantTotalArgs, lambda con, a: analytics.merchant_total(con, a.merchant, a.month)),
    Tool("monthly_spend",
         "Total spending for every month, oldest first. Use it for the total spent in a month, spending trends, "
         "or which month had the highest or lowest spending. Takes no parameters.",
         NoArgs, lambda con, a: analytics.monthly_spend(con)),
    Tool("month_over_month",
         "Compare one month's total spending with the previous month. Returns total, previous_total, change "
         "and change_pct. The month parameter is required.",
         MonthOverMonthArgs, lambda con, a: analytics.month_over_month(con, a.month)),
    # Renamed from "find_subscriptions": the old name promised subscriptions only, but the tool also returns
    # rent and regular bills, and the word "subscriptions" pulled the model in for category-total questions.
    # (The Python function in analytics.py keeps its name: the model only ever sees the tool name.)
    Tool("find_recurring_charges",
         "Lists recurring monthly charges: subscriptions (streaming, software, gym) together with rent and "
         "regular bills, each with its average monthly amount and the first and last month it appeared. Use it to "
         "see WHICH recurring charges exist, what each costs per month, or when one started. Do NOT use it to "
         "total spending in a month or a category: use spend_by_category for that. Takes no parameters.",
         NoArgs, lambda con, a: analytics.find_subscriptions(con)),
    Tool("search_transactions",
         "Find individual transactions, newest first. Every filter is optional: merchant (partial name), "
         "category, month, min_amount, max_amount, limit. Use it to list or look up specific purchases.",
         SearchTransactionsArgs,
         lambda con, a: analytics.search_transactions(con, a.merchant, a.category, a.month,
                                                      a.min_amount, a.max_amount, a.limit)),
    Tool("find_duplicates",
         "Possible duplicate charges: the same merchant, date and amount charged more than once. "
         "Takes no parameters.",
         NoArgs, lambda con, a: analytics.find_duplicates(con)),
    Tool("find_unusual_charges",
         "Unusually large charges worth a second look (one-off big purchases or charges far above a merchant's "
         "usual amount). Optional parameters min_amount and factor.",
         UnusualChargesArgs, lambda con, a: analytics.find_unusual_charges(con, a.min_amount, a.factor)),
]

# Lookup by name, so execute_tool can find the tool the model asked for.
REGISTRY: dict[str, Tool] = {t.name: t for t in TOOLS}


def _simplify(schema: dict) -> dict:
    """Pydantic's JSON schema is verbose (titles, anyOf for optionals). Small models do better with a plain one.

    Example: Pydantic writes an optional string as {"anyOf": [{"type": "string"}, {"type": "null"}], "title": ...}.
    We turn that into {"type": "string", "description": ...}, which is much easier for a 4B model to follow.
    """
    schema = copy.deepcopy(schema)           # never modify the original
    schema.pop("title", None)
    for name, prop in list(schema.get("properties", {}).items()):
        prop.pop("title", None)
        if prop.get("default") is None:
            prop.pop("default", None)        # "default": null only adds noise
        # Optional[X] appears as anyOf [X, null]. Keep X, drop the null alternative.
        options = [o for o in prop.pop("anyOf", []) if o.get("type") != "null"]
        if len(options) == 1:
            prop.update(options[0])
    return schema


def tool_schemas() -> list[dict]:
    """The tool list in the format chat APIs expect. loop.py sends this to the model on every call.

    Shape: [{"type": "function", "function": {"name", "description", "parameters": <JSON schema>}}, ...]
    """
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": _simplify(t.args_model.model_json_schema())}}
            for t in TOOLS]


def execute_tool(con, name: str, arguments: Any) -> tuple[Any, str | None, dict | None]:
    """Validate and run one tool call. Returns (result, error, validated_arguments).

    Never raises for bad model input: every problem becomes an error string the model can read.
    Exactly one of `result` / `error` is meaningful: on success error is None; on failure result is None.
    The loop sends whichever one exists back to the model, so it can fix its call and try again.
    """
    # 1. Does the tool exist? (Models sometimes invent tool names.)
    tool = REGISTRY.get(name)
    if tool is None:
        return None, f"Unknown tool '{name}'. Available tools: {', '.join(REGISTRY)}.", None

    # 2. Arguments should be a dict. Some models send a JSON string instead, so accept that too.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return None, f"Arguments for {name} must be a JSON object.", None
    if not isinstance(arguments, dict):
        return None, f"Arguments for {name} must be a JSON object.", None

    # 3. Validate against the tool's Pydantic model: right names, right types, within allowed ranges.
    #    Pydantic also coerces harmless mismatches (the string "3" becomes the int 3).
    try:
        args = tool.args_model.model_validate(arguments)
    except ValidationError as exc:
        # Turn Pydantic's errors into one readable sentence, and list the valid parameter names
        # so the model can see what it should have sent.
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
        params = ", ".join(_simplify(tool.args_model.model_json_schema()).get("properties", {})) or "none"
        return None, f"Invalid arguments for {name}: {problems}. Valid parameters: {params}.", None

    # 4. Run the real function. Types were fine, but values can still be wrong (for example a month
    #    that is not YYYY-MM): analytics raises ValueError with a helpful message, which we pass on.
    try:
        result = tool.fn(con, args)
    except ValueError as exc:
        return None, f"{name} failed: {exc}", args.model_dump()

    # 5. Empty results get a hint. A bare [] gives the model nothing to recover with, and a small model may
    #    conclude "no such data" when really one of its own filters was too narrow (eval case q18). So we say which
    #    filters were applied and suggest retrying without any the user did not ask for.
    if isinstance(result, list) and not result:
        used = args.model_dump(exclude_none=True, exclude_defaults=True)
        note = "No rows matched."
        if used:
            note += (f" Filters used: {json.dumps(used)}. If the user did not ask for one of these filters, "
                     "call the tool again without it.")
        result = {"rows": [], "note": note}
    return result, None, args.model_dump()
