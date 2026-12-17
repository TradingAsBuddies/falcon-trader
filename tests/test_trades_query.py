"""FAL-62: /api/trades date window, limit, and monthly rollup."""

import pytest

from falcon_trader.trades_query import (
    MAX_LIMIT, QueryError, build_trades_query, monthly_rollup,
)


def test_no_args_keeps_latest_50():
    sql, params = build_trades_query({})
    assert sql.endswith("ORDER BY timestamp DESC LIMIT 50")
    assert "WHERE" not in sql and params == ()


def test_window_is_inclusive_of_end_date():
    sql, params = build_trades_query({"start": "2026-12-01", "end": "2026-12-31"})
    assert "timestamp >= %s AND timestamp < %s" in sql
    assert params == ("2026-12-01", "2027-01-01")


def test_limit_is_capped_and_order_respected():
    sql, _ = build_trades_query({"limit": "999999", "order": "asc"})
    assert sql.endswith(f"ORDER BY timestamp ASC LIMIT {MAX_LIMIT}")


@pytest.mark.parametrize("args", [
    {"start": "12/01/2026"},
    {"end": "2026-13-01"},
    {"start": "2026-12-10", "end": "2026-12-01"},
    {"limit": "abc"},
    {"limit": "0"},
    {"order": "sideways"},
    {"order": "desc; DROP TABLE orders"},
])
def test_bad_args_raise(args):
    with pytest.raises(QueryError):
        build_trades_query(args)


def test_values_never_interpolated_into_sql():
    sql, params = build_trades_query({"start": "2026-12-01"})
    assert "2026-12-01" not in sql and params == ("2026-12-01",)


def test_monthly_rollup_counts_sells_only():
    trades = [
        {"side": "BUY", "pnl": 0, "timestamp": "2026-11-28 15:00:00"},
        {"side": "SELL", "pnl": -10.0, "timestamp": "2026-11-30 15:00:00"},
        {"side": "SELL", "pnl": 25.5, "timestamp": "2026-12-02 15:00:00"},
        {"side": "sell", "pnl": -5.0, "timestamp": "2026-12-03 15:00:00"},
        {"side": "SELL", "pnl": 0, "timestamp": "2026-12-04 15:00:00"},
    ]
    nov, dec = monthly_rollup(trades)
    assert nov == {"month": "2026-11", "closed": 1, "winners": 0, "losers": 1, "netPnl": -10.0,
                   "bestTrade": -10.0, "worstTrade": -10.0, "winRate": 0.0}
    assert dec["closed"] == 3 and dec["winners"] == 1 and dec["losers"] == 1
    assert dec["netPnl"] == 20.5 and dec["bestTrade"] == 25.5 and dec["worstTrade"] == -5.0


def test_monthly_rollup_empty():
    assert monthly_rollup([]) == []
