"""FAL-57: /api/trades/summary reported zero trades against PostgreSQL."""

import sqlite3
from decimal import Decimal

import pytest

from falcon_trader.trade_stats import summarize_orders


def _rows():
    return [
        {"symbol": "AUID", "side": "BUY", "quantity": Decimal("100"), "price": Decimal("5.00"), "timestamp": 1},
        {"symbol": "VEEA", "side": "buy", "quantity": Decimal("50"), "price": Decimal("10.00"), "timestamp": 2},
        {"symbol": "AUID", "side": "SELL", "quantity": Decimal("100"), "price": Decimal("4.50"), "timestamp": 3},
        {"symbol": "VEEA", "side": "sell", "quantity": Decimal("20"), "price": Decimal("12.00"), "timestamp": 4},
        {"symbol": "VEEA", "side": "SELL", "quantity": Decimal("30"), "price": Decimal("11.00"), "timestamp": 5},
        {"symbol": "GHOST", "side": "SELL", "quantity": Decimal("10"), "price": Decimal("1.00"), "timestamp": 6},
    ]


def test_dict_rows_like_realdictcursor_are_counted():
    s = summarize_orders(_rows())
    assert s["totalTrades"] == 3
    assert s["winningTrades"] == 2 and s["losingTrades"] == 1
    assert s["totalPnL"] == pytest.approx(-50 + 40 + 30)
    assert s["bestTrade"] == pytest.approx(40)
    assert s["worstTrade"] == pytest.approx(-50)
    assert all(isinstance(v, (int, float)) for v in s.values())


def test_sqlite_rows_still_work():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE orders (symbol, side, quantity, price, timestamp)")
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)",
                     [(r["symbol"], r["side"], float(r["quantity"]), float(r["price"]), r["timestamp"])
                      for r in _rows()])
    rows = conn.execute("SELECT symbol, side, quantity, price, timestamp FROM orders ORDER BY timestamp").fetchall()
    assert summarize_orders(rows)["totalTrades"] == 3


def test_partial_lot_close_carries_remainder():
    rows = [
        {"symbol": "X", "side": "BUY", "quantity": 10, "price": 1.0, "timestamp": 1},
        {"symbol": "X", "side": "BUY", "quantity": 10, "price": 2.0, "timestamp": 2},
        {"symbol": "X", "side": "SELL", "quantity": 15, "price": 3.0, "timestamp": 3},
        {"symbol": "X", "side": "SELL", "quantity": 5, "price": 3.0, "timestamp": 4},
    ]
    s = summarize_orders(rows)
    assert s["totalTrades"] == 2
    assert s["totalPnL"] == pytest.approx((45 - 20) + (15 - 10))


def test_empty():
    assert summarize_orders([])["totalTrades"] == 0
