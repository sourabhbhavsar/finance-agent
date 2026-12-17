"""Tests compare DuckDB results against ground truth computed independently from the raw CSVs
and labels.csv (labels are allowed in tests, never in agent code)."""
import csv
from collections import defaultdict
from pathlib import Path

import pytest

from finance import analytics
from finance.data import DEFAULT_DATA_DIR, get_connection, normalize_merchant

DATA = Path(DEFAULT_DATA_DIR)
NON_SPEND = {"Income", "Transfer"}


@pytest.fixture(scope="module")
def con():
    return get_connection(DATA)


def _read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def _truth():
    """Return [(month 'YYYY-MM', true_category, spend)] computed in plain Python."""
    labels = {r["reference_id"]: r["category"] for r in _read("labels.csv")}
    rows = []
    for r in _read("credit_card.csv"):
        m, d, y = r["Transaction Date"].split("/")
        spend = float(r["Debit"] or 0) - float(r["Credit"] or 0)
        rows.append((f"{y}-{m}", labels[r["Reference ID"]], spend))
    for r in _read("checking.csv"):
        rows.append((r["Posting Date"][:7], labels[r["Reference ID"]], -float(r["Amount"])))
    return [(m, c, s) for m, c, s in rows if c not in NON_SPEND]


def test_row_count(con):
    expected = len(_read("credit_card.csv")) + len(_read("checking.csv"))
    assert con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == expected


def test_amount_signs(con):
    # card purchases are money out, paychecks are money in
    assert con.execute("SELECT MAX(amount) FROM transactions WHERE source='credit_card' AND merchant <> 'Whole Foods'").fetchone()[0] < 0
    assert con.execute("SELECT MIN(amount) FROM transactions WHERE merchant = 'Acme Corp'").fetchone()[0] > 0


@pytest.mark.parametrize("raw,expected", [
    ("AMZN Mktp US*2K4TT1", "Amazon"),
    ("SQ *BLUE BOTTLE COFFEE", "Blue Bottle Coffee"),
    ("UBER   *TRIP HELP.UBER.COM", "Uber"),
    ("WHOLEFDS #10234 SAN FRANCISCO CA", "Whole Foods"),
    ("PGANDE WEB ONLINE", "PG&E"),
    ("TST* SOME NEW CAFE 123", "Some New Cafe"),   # fallback for unknown merchants
])
def test_normalize_merchant(raw, expected):
    assert normalize_merchant(raw) == expected


def test_groceries_march_matches_truth(con):
    # March includes a Whole Foods refund, so this also checks refunds net out.
    expected = round(sum(s for m, c, s in _truth() if m == "2026-03" and c == "Groceries"), 2)
    got = {r["category"]: r["total"] for r in analytics.spend_by_category(con, "2026-03")}
    assert got["Groceries"] == pytest.approx(expected, abs=0.01)


def test_monthly_spend_matches_truth(con):
    truth = defaultdict(float)
    for m, _, s in _truth():
        truth[m] += s
    got = {r["month"]: r["total"] for r in analytics.monthly_spend(con)}
    assert set(got) == set(truth)
    for m, total in truth.items():
        assert got[m] == pytest.approx(total, abs=0.01)


def test_top_merchants_sorted_and_limited(con):
    top = analytics.top_merchants(con, limit=3)
    assert len(top) == 3
    assert top[0]["total"] >= top[1]["total"] >= top[2]["total"]
    assert top[0]["merchant"] == "Rent"  # 2,450 a month dwarfs everything else


def test_month_over_month(con):
    r = analytics.month_over_month(con, "2026-08")  # August has the flight and hotel
    assert r["previous_month"] == "2026-07"
    assert r["change"] > 1500
    assert r["change_pct"] > 0


def test_find_subscriptions(con):
    names = {r["merchant"] for r in analytics.find_subscriptions(con)}
    assert {"Netflix", "Spotify", "Claude Pro", "NYT Digital", "Rent"} <= names
    assert "Amazon" not in names      # many charges per month
    assert "PG&E" not in names        # amount varies too much


def test_find_subscriptions_first_months(con):
    subs = {r["merchant"]: r for r in analytics.find_subscriptions(con)}
    assert subs["Claude Pro"]["first_month"] == "2026-05"
    assert subs["NYT Digital"]["first_month"] == "2026-07"


@pytest.mark.parametrize("bad", ["2026-13", "26-01", "October", "2026-1"])
def test_invalid_month_rejected(con, bad):
    with pytest.raises(ValueError):
        analytics.spend_by_category(con, bad)


def test_search_by_merchant_and_month(con):
    rows = analytics.search_transactions(con, merchant="whole foods", month="2026-03")
    assert rows, "expected at least one Whole Foods purchase in March"
    assert all(r["merchant"] == "Whole Foods" and r["date"].startswith("2026-03") for r in rows)
    assert [r["date"] for r in rows] == sorted((r["date"] for r in rows), reverse=True)


def test_search_amount_filter_and_category(con):
    rows = analytics.search_transactions(con, category="groceries", min_amount=100)
    assert rows and all(r["amount"] >= 100 and r["category"] == "Groceries" for r in rows)


def test_search_limit_is_enforced(con):
    assert len(analytics.search_transactions(con, limit=5)) == 5
    with pytest.raises(ValueError):
        analytics.search_transactions(con, limit=500)


def test_search_excludes_refunds(con):
    # the March Whole Foods refund (a credit) must not show up as a purchase
    rows = analytics.search_transactions(con, merchant="whole foods", month="2026-03", limit=50)
    assert all(r["amount"] > 0 for r in rows)


def test_find_duplicates_finds_the_planted_one(con):
    dups = analytics.find_duplicates(con)
    planted = [d for d in dups if d["merchant"] == "Amazon" and d["date"] == "2026-04-12"]
    assert len(planted) == 1
    assert planted[0]["occurrences"] == 2 and planted[0]["amount"] == 64.20
    assert len(planted[0]["txn_ids"]) == 2


def test_find_unusual_charges_flags_the_trip(con):
    flagged = {r["merchant"] for r in analytics.find_unusual_charges(con)}
    assert {"United Airlines", "Marriott"} <= flagged
    assert "Rent" not in flagged      # large but perfectly regular


def test_merchant_total_whole_period(con):
    rows = analytics.merchant_total(con, "comcast")
    assert len(rows) == 1 and rows[0]["merchant"] == "Comcast"
    assert rows[0]["total"] == pytest.approx(12 * 79.99, abs=0.01)
    assert rows[0]["charges"] == 12


def test_merchant_total_nets_out_refunds(con):
    # March has a $32.15 Whole Foods refund, which must reduce the month's total
    purchases = analytics.search_transactions(con, merchant="whole foods", month="2026-03", limit=50)
    expected = round(sum(r["amount"] for r in purchases) - 32.15, 2)
    got = analytics.merchant_total(con, "whole foods", "2026-03")
    assert got[0]["total"] == pytest.approx(expected, abs=0.01)


def test_merchant_total_partial_name_no_match_and_validation(con):
    assert analytics.merchant_total(con, "WHOLE")[0]["merchant"] == "Whole Foods"
    assert analytics.merchant_total(con, "no such merchant") == []
    with pytest.raises(ValueError):
        analytics.merchant_total(con, "  ")
    with pytest.raises(ValueError):
        analytics.merchant_total(con, "comcast", "2026-13")


def test_find_unusual_charges_threshold(con):
    flagged = {r["merchant"] for r in analytics.find_unusual_charges(con, min_amount=1000)}
    assert flagged == {"United Airlines"}
