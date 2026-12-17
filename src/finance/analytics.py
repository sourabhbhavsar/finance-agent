"""Milestone 2: deterministic analytics over the `transactions` view.

WHERE THIS FITS
  data.py (builds the view)  ->  analytics.py (this file)  ->  agent/tools.py (exposes these to the model)

Every function takes a DuckDB connection (from data.get_connection) and returns small, JSON-friendly
results (lists of dicts). The model never does arithmetic: these functions do. They are unit-tested
(tests/test_analytics.py), so when the agent reports a number you know where it came from.

Conventions used by every function below:
  - Months are 'YYYY-MM' strings and are validated before any SQL runs.
  - Dollar amounts come back as floats rounded to cents.
  - Results are small on purpose, so raw data never floods the model's context window.
  - Values from the caller (month, merchant, amounts...) are always passed as `?` parameters, never
    pasted into the SQL text. That prevents SQL injection. The only value formatted into the SQL string
    is `limit`, and only after int() has been applied to it.
"""
from __future__ import annotations

import re
from decimal import Decimal

import duckdb

# Exactly 4 digits, a dash, then 01-12. Rejects '2026-13', '26-01', 'October' and '2026-1'.
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _check_month(month: str | None) -> None:
    """Raise ValueError unless month is None or looks like 'YYYY-MM'.

    The error text is shown to the model by the agent loop, so it says what a correct value looks like.
    """
    if month is not None and not _MONTH_RE.match(month):
        raise ValueError(f"month must look like 'YYYY-MM', got {month!r}")


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[dict]:
    """Run a query and return rows as a list of {column: value} dicts.

    DuckDB returns DECIMAL columns as Python Decimal objects, which are not JSON-serializable, so they are
    converted to floats here. Every function below goes through this helper.
    """
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]          # column names from the query
    out = []
    for row in cur.fetchall():
        out.append({c: (float(v) if isinstance(v, Decimal) else v) for c, v in zip(cols, row)})
    return out


def _month_filter(month: str | None) -> tuple[str, list]:
    """Return (SQL fragment, parameters) that restricts a query to one month, or ('', []) for all months."""
    if month is None:
        return "", []
    return "AND strftime(txn_date, '%Y-%m') = ?", [month]


def spend_by_category(con: duckdb.DuckDBPyConnection, month: str | None = None) -> list[dict]:
    """Total spend per category (net of refunds), largest first. month='YYYY-MM' optional.

    `spend <> 0` removes Income and Transfer rows (their spend is 0). Refunds have negative spend, so they
    reduce their category's total automatically.
    """
    _check_month(month)
    where, params = _month_filter(month)
    return _rows(con, f"""
        SELECT category, ROUND(SUM(spend), 2) AS total
        FROM transactions WHERE spend <> 0 {where}
        GROUP BY category ORDER BY total DESC
    """, params)


def top_merchants(con: duckdb.DuckDBPyConnection, month: str | None = None, limit: int = 5) -> list[dict]:
    """Merchants with the highest total spend (optionally within one month), with transaction counts.

    limit is capped at 50 so a single call cannot dump the whole dataset into the model's context.
    """
    _check_month(month)
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    where, params = _month_filter(month)
    return _rows(con, f"""
        SELECT merchant, ROUND(SUM(spend), 2) AS total, COUNT(*) AS transactions
        FROM transactions WHERE spend <> 0 {where}
        GROUP BY merchant ORDER BY total DESC LIMIT {int(limit)}
    """, params)


def monthly_spend(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Total spend per month, oldest first. Used for trends, 'highest month', and by month_over_month."""
    return _rows(con, """
        SELECT strftime(txn_date, '%Y-%m') AS month, ROUND(SUM(spend), 2) AS total
        FROM transactions WHERE spend <> 0
        GROUP BY month ORDER BY month
    """)


def month_over_month(con: duckdb.DuckDBPyConnection, month: str) -> dict:
    """Compare a month's total spend with the previous month.

    Returns total, previous_total, the dollar change and the percent change (None if the previous month
    had no spending, since dividing by zero is meaningless). Doing this subtraction here, and not in the
    model, is exactly why this function exists.
    """
    _check_month(month)
    if month is None:
        raise ValueError("month is required")
    year, mm = int(month[:4]), int(month[5:])
    # Previous month, wrapping January back to December of the previous year.
    prev = f"{year - 1}-12" if mm == 1 else f"{year}-{mm - 1:02d}"
    totals = {r["month"]: r["total"] for r in monthly_spend(con)}
    cur_total, prev_total = totals.get(month, 0.0), totals.get(prev, 0.0)
    change = round(cur_total - prev_total, 2)
    pct = round(change / prev_total * 100, 1) if prev_total else None
    return {"month": month, "total": cur_total, "previous_month": prev,
            "previous_total": prev_total, "change": change, "change_pct": pct}


def find_subscriptions(con: duckdb.DuckDBPyConnection, min_months: int = 3,
                       max_variation: float = 0.15) -> list[dict]:
    """Recurring charges: one charge per month, for at least `min_months` months, with a steady amount.

    max_variation is the allowed spread (std-dev / mean) of the monthly amount. 0.15 lets Netflix's price
    increase through but rejects a utility bill that swings with the seasons.
    """
    return _rows(con, """
        -- Step 1: for each merchant and month, the total charged and how many charges there were.
        WITH monthly AS (
            SELECT merchant, strftime(txn_date, '%Y-%m') AS month,
                   SUM(spend) AS total, COUNT(*) AS n
            FROM transactions WHERE spend > 0
            GROUP BY merchant, month
        )
        -- Step 2: per merchant, keep only the ones that look like subscriptions:
        --   months seen >= min_months   (first parameter)
        --   MAX(n) = 1                  never more than one charge in a month
        --   relative spread <= max_variation   (second parameter): the amount is steady
        SELECT merchant,
               COUNT(*) AS months,
               ROUND(AVG(total), 2) AS avg_monthly,
               MIN(month) AS first_month,
               MAX(month) AS last_month
        FROM monthly
        GROUP BY merchant
        HAVING COUNT(*) >= ? AND MAX(n) = 1 AND STDDEV_POP(total) / AVG(total) <= ?
        ORDER BY avg_monthly DESC
    """, [min_months, max_variation])


def search_transactions(con: duckdb.DuckDBPyConnection, merchant: str | None = None,
                        category: str | None = None, month: str | None = None,
                        min_amount: float | None = None, max_amount: float | None = None,
                        limit: int = 20) -> list[dict]:
    """Find individual transactions, newest first. All filters are optional and combined with AND.

    merchant   : case-insensitive substring match ('whole' matches 'Whole Foods')
    min/max    : bounds on the amount spent (positive numbers; refunds are excluded)
    limit      : hard cap of 50 rows, so raw data never floods the model's context
    """
    _check_month(month)
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    # Build the WHERE clause one filter at a time. `clauses` holds SQL fragments that contain `?`
    # placeholders; `params` holds the matching values in the same order.
    clauses, params = ["spend > 0"], []             # spend > 0 = purchases only (no refunds/income)
    if merchant:
        clauses.append("merchant ILIKE ?")          # ILIKE = case-insensitive LIKE
        params.append(f"%{merchant}%")              # % wildcards on both sides = "contains"
    if category:
        clauses.append("lower(category) = lower(?)")
        params.append(category)
    if month:
        clauses.append("strftime(txn_date, '%Y-%m') = ?")
        params.append(month)
    if min_amount is not None:                      # `is not None` so a legitimate 0 is not skipped
        clauses.append("spend >= ?")
        params.append(min_amount)
    if max_amount is not None:
        clauses.append("spend <= ?")
        params.append(max_amount)
    return _rows(con, f"""
        SELECT txn_id, CAST(txn_date AS VARCHAR) AS date, merchant, category,
               ROUND(spend, 2) AS amount, raw_description
        FROM transactions WHERE {' AND '.join(clauses)}
        ORDER BY txn_date DESC, txn_id LIMIT {int(limit)}
    """, params)


def find_duplicates(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Possible duplicate charges: same account, merchant, date and amount, more than once.

    These are only *possible* duplicates (two identical coffees on one day are legitimate).
    LIST(txn_id ...) collects the ids of the matching rows so you can look at each one.
    """
    return _rows(con, """
        SELECT merchant, CAST(txn_date AS VARCHAR) AS date, ROUND(spend, 2) AS amount,
               COUNT(*) AS occurrences, LIST(txn_id ORDER BY txn_id) AS txn_ids
        FROM transactions WHERE spend > 0
        GROUP BY source, merchant, txn_date, spend
        HAVING COUNT(*) > 1
        ORDER BY txn_date
    """)


def find_unusual_charges(con: duckdb.DuckDBPyConnection, min_amount: float = 300.0,
                         factor: float = 3.0) -> list[dict]:
    """Large charges worth a second look.

    A charge is flagged when it is at least `min_amount` AND either:
      - the merchant has fewer than 3 charges in total (a one-off), or
      - it is more than `factor` times that merchant's typical (median) charge.
    The median is used because, unlike the average, one huge charge does not drag it upward.
    """
    return _rows(con, """
        -- Per merchant: how many charges, and the median charge.
        WITH stats AS (
            SELECT merchant, COUNT(*) AS charges, MEDIAN(spend) AS typical
            FROM transactions WHERE spend > 0
            GROUP BY merchant
        )
        -- Join each transaction to its merchant's stats and keep the ones that are big AND unusual.
        SELECT t.txn_id, CAST(t.txn_date AS VARCHAR) AS date, t.merchant,
               ROUND(t.spend, 2) AS amount, ROUND(s.typical, 2) AS merchant_typical,
               s.charges AS merchant_charges
        FROM transactions t JOIN stats s ON t.merchant = s.merchant
        WHERE t.spend >= ? AND (s.charges < 3 OR t.spend > ? * s.typical)
        ORDER BY t.spend DESC
    """, [min_amount, factor])


def merchant_total(con: duckdb.DuckDBPyConnection, merchant: str, month: str | None = None) -> list[dict]:
    """Total paid to a merchant (net of refunds), optionally within one month.

    `merchant` is a case-insensitive substring ('comcast' matches 'Comcast'), so one call can match more than
    one merchant; there is one row per matching merchant, largest first. An empty list means no merchant
    matched. This exists so the model never has to add up individual charges itself.
    """
    _check_month(month)
    if not merchant or not merchant.strip():
        raise ValueError("merchant is required")
    where, month_params = _month_filter(month)
    return _rows(con, f"""
        SELECT merchant,
               ROUND(SUM(spend), 2) AS total,
               COUNT(*) AS charges,
               CAST(MIN(txn_date) AS VARCHAR) AS first_date,
               CAST(MAX(txn_date) AS VARCHAR) AS last_date
        FROM transactions
        WHERE spend <> 0 AND merchant ILIKE ? {where}
        GROUP BY merchant ORDER BY total DESC LIMIT 10
    """, [f"%{merchant.strip()}%"] + month_params)
