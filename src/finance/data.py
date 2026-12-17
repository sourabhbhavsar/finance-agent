"""Milestone 1: load bank/card CSVs into DuckDB and expose one unified `transactions` view.

WHERE THIS FITS
  CSV files  ->  data.py (this file)  ->  analytics.py  ->  agent/tools.py  ->  the agent
  Everything downstream reads the `transactions` view built here and never touches the CSVs.

The two source files have different formats (like real bank exports):
  credit_card.csv : MM/DD/YYYY dates, separate Debit / Credit columns
  checking.csv    : ISO dates, one signed Amount column

The `transactions` view normalizes both into one table with these columns:
  txn_id, source, txn_date, raw_description, merchant, category, amount, spend

  amount : signed. Negative = money out, positive = money in.
  spend  : money spent (positive), net of refunds. 0 for Income and Transfer rows.
           Analytics sum this column, so paychecks and card payments never count as spending.

NOTE: `category` comes from three places (see the precedence in get_connection). The rule table in this
file is deliberately small, so many merchants stay 'Uncategorized' until the LLM step (finance/ingest.py)
fills them in. The agent code must never read labels.csv: that file is only the answer key for evals.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import duckdb

# parents[2] = project root (agent/): this file is agent/src/finance/data.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

# ---------------------------------------------------------------------------------------------------
# Merchant cleaning rules.
# Each entry is (regex, clean merchant name). The regex is tested against the UPPERCASED raw
# description, and the FIRST match wins, so put specific patterns before general ones.
# Example: "AMZN Mktp US*2K4TT1" -> matches r"AMZN|AMAZON" -> "Amazon".
# ---------------------------------------------------------------------------------------------------
MERCHANT_RULES: list[tuple[str, str]] = [
    (r"WHOLEFDS|WHOLE FOODS", "Whole Foods"),
    (r"TRADER JOE", "Trader Joe's"),
    (r"SAFEWAY", "Safeway"),
    (r"CHIPOTLE", "Chipotle"),
    (r"BLUE BOTTLE", "Blue Bottle Coffee"),
    (r"STARBUCKS", "Starbucks"),
    (r"RAMEN HOUSE", "Local Ramen House"),
    (r"^UBER\b", "Uber"),                       # ^ and \b avoid matching words that merely contain "uber"
    (r"\bSHELL\b", "Shell"),
    (r"CLIPPER", "Clipper"),
    (r"AMZN|AMAZON", "Amazon"),
    (r"\bTARGET\b", "Target"),
    (r"\bCVS\b", "CVS Pharmacy"),
    (r"\bAMC\b", "AMC Theatres"),
    (r"NETFLIX", "Netflix"),
    (r"SPOTIFY", "Spotify"),
    (r"APPLE\.COM/BILL", "iCloud Storage"),
    (r"PLANET FITNESS", "Gym Membership"),
    (r"ANTHROPIC|CLAUDE\.AI", "Claude Pro"),
    (r"NYTIMES", "NYT Digital"),
    (r"LANDLORD", "Rent"),
    (r"PGANDE", "PG&E"),
    (r"COMCAST", "Comcast"),
    (r"T-MOBILE", "T-Mobile"),
    (r"PAYROLL", "Acme Corp"),
    (r"PAYMENT TO CREDIT CARD", "Credit Card Payment"),
    (r"UNITED AIRLINES", "United Airlines"),
    (r"MARRIOTT", "Marriott"),
]

# Known-merchant -> category rules (clean merchant name in, category out).
# Dining, Shopping, Health, Entertainment and Travel are intentionally left out, so those
# merchants stay 'Uncategorized' here and are handled by the LLM ingestion step instead.
CATEGORY_BY_MERCHANT: dict[str, str] = {
    "Whole Foods": "Groceries", "Trader Joe's": "Groceries", "Safeway": "Groceries",
    "Uber": "Transport", "Shell": "Transport", "Clipper": "Transport",
    "Netflix": "Subscriptions", "Spotify": "Subscriptions", "iCloud Storage": "Subscriptions",
    "Gym Membership": "Subscriptions", "Claude Pro": "Subscriptions", "NYT Digital": "Subscriptions",
    "Rent": "Rent", "PG&E": "Utilities", "Comcast": "Utilities", "T-Mobile": "Utilities",
    "Acme Corp": "Income", "Credit Card Payment": "Transfer",
}

# Categories that are money moving around, not money spent. (The SQL view below hard-codes the same two
# names; this tuple documents the intent.)
NON_SPEND_CATEGORIES = ("Income", "Transfer")


def normalize_merchant(raw: str) -> str:
    """Turn a messy bank description into a clean merchant name.

    Registered inside DuckDB as a SQL function (see get_connection), so SQL can call
    normalize_merchant(raw_description) on every row.
    """
    text = (raw or "").upper()
    for pattern, clean in MERCHANT_RULES:
        if re.search(pattern, text):
            return clean
    # Fallback for merchants we have no rule for: strip processor prefixes like "SQ *" / "TST*"
    # and everything from the first store/reference number onwards, then Title Case what is left.
    text = re.sub(r"^(SQ|TST|PAYPAL|PP)\s*\*\s*", "", text)
    text = re.sub(r"[#*]?\s*\d+\b.*$", "", text).strip()
    return text.title() or "Unknown"


def categorize(merchant: str) -> str:
    """Rule-based category for a clean merchant name ('Uncategorized' if we have no rule).

    Also registered as a SQL function. Not to be confused with finance/categorize.py, which
    is the LLM-based categorizer.
    """
    return CATEGORY_BY_MERCHANT.get(merchant, "Uncategorized")


def get_connection(data_dir: str | os.PathLike | None = None,
                   categories_db: str | os.PathLike | None = None) -> duckdb.DuckDBPyConnection:
    """Return an in-memory DuckDB connection with a ready `transactions` view.

    Every call builds a fresh in-memory database that reads the CSVs, so there is nothing to
    migrate or clean up. Analytics functions, tools and evals all start from this one function.

    Data directory resolution: argument, then $FINANCE_DATA_DIR, then data/synthetic.

    categories_db: path to the SQLite file written by `finance.ingest` / `finance.store`.
      None (default) = rule-based categories only, which keeps tests deterministic.
      Category precedence: your correction > known-merchant rule > LLM prediction > 'Uncategorized'.
    """
    data_dir = Path(data_dir or os.environ.get("FINANCE_DATA_DIR") or DEFAULT_DATA_DIR)
    cc, ck = data_dir / "credit_card.csv", data_dir / "checking.csv"
    for f in (cc, ck):
        if not f.exists():
            raise FileNotFoundError(f"Missing {f}. Run scripts/generate_synthetic_data.py first.")

    con = duckdb.connect(":memory:")

    # Make our Python functions callable from SQL. DuckDB calls them once per row.
    # (These need NumPy installed, which is why numpy is in pyproject.toml.)
    con.create_function("normalize_merchant", normalize_merchant)
    con.create_function("categorize", categorize)

    # Step 1: raw_transactions = both CSVs stacked into one shape (UNION ALL).
    #   read_csv(..., all_varchar=true) reads every column as text, and we cast explicitly below.
    #   Card export: amount = Credit - Debit (so purchases are negative, refunds positive).
    #   Checking export: Amount is already signed.
    #   DECIMAL(12,2) is exact money arithmetic, so no floating-point drift in sums.
    con.execute(f"""
        CREATE VIEW raw_transactions AS
        SELECT 'credit_card' AS source,
               "Reference ID" AS txn_id,
               CAST(strptime("Transaction Date", '%m/%d/%Y') AS DATE) AS txn_date,
               "Merchant Description" AS raw_description,
               CAST(COALESCE(TRY_CAST("Credit" AS DECIMAL(12,2)), 0)
                  - COALESCE(TRY_CAST("Debit" AS DECIMAL(12,2)), 0) AS DECIMAL(12,2)) AS amount
        FROM read_csv('{cc.as_posix()}', header = true, all_varchar = true)
        UNION ALL
        SELECT 'checking', "Reference ID", CAST("Posting Date" AS DATE), "Description",
               CAST("Amount" AS DECIMAL(12,2))
        FROM read_csv('{ck.as_posix()}', header = true, all_varchar = true)
    """)

    # Step 2: two small lookup tables for categories stored by earlier runs.
    #   user_categories = your corrections, llm_categories = model predictions.
    #   They always exist (possibly empty) so the view below can LEFT JOIN them unconditionally.
    con.execute("CREATE TABLE user_categories (raw_description VARCHAR PRIMARY KEY, category VARCHAR)")
    con.execute("CREATE TABLE llm_categories (raw_description VARCHAR PRIMARY KEY, category VARCHAR)")
    if categories_db is not None:
        from finance.store import load_categories  # local import: store depends on categorize only

        # load_categories reads the SQLite file and returns {'user': {...}, 'llm': {...}}.
        stored = load_categories(categories_db)
        for table, key in (("user_categories", "user"), ("llm_categories", "llm")):
            rows = list(stored[key].items())
            if rows:
                con.executemany(f"INSERT INTO {table} VALUES (?, ?)", rows)

    # Step 3: the `transactions` view that everything else queries.
    #   Inner query: add the clean merchant, then the rule-based category.
    #   Category CASE (this is the precedence rule): user correction, else known-merchant rule,
    #   else LLM prediction, else 'Uncategorized'.
    #   Outer query: add `spend` = -amount, except Income/Transfer rows, which count as 0.
    con.execute("""
        CREATE VIEW transactions AS
        SELECT txn_id, source, txn_date, raw_description, merchant, category, amount,
               CASE WHEN category IN ('Income', 'Transfer') THEN CAST(0 AS DECIMAL(12,2))
                    ELSE -amount END AS spend
        FROM (
            SELECT r.txn_id, r.source, r.txn_date, r.raw_description, r.merchant, r.amount,
                   CASE WHEN u.category IS NOT NULL THEN u.category                   -- 1. your correction
                        WHEN r.rule_category <> 'Uncategorized' THEN r.rule_category  -- 2. known-merchant rule
                        WHEN l.category IS NOT NULL THEN l.category                   -- 3. LLM prediction
                        ELSE 'Uncategorized' END AS category                          -- 4. nothing known
            FROM (
                SELECT *, categorize(merchant) AS rule_category
                FROM (SELECT *, normalize_merchant(raw_description) AS merchant FROM raw_transactions)
            ) r
            LEFT JOIN user_categories u ON u.raw_description = r.raw_description
            LEFT JOIN llm_categories  l ON l.raw_description = r.raw_description
        )
    """)
    return con
