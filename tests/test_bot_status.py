"""FAL-61: bot status reports real order activity, not just the watchlist."""

import sqlite3
from datetime import date

from falcon_trader.bot_status import order_activity


class _DB:
    def __init__(self):
        self.c = sqlite3.connect(":memory:")
        self.c.row_factory = sqlite3.Row
        self.c.execute("CREATE TABLE orders (symbol, side, quantity, price, timestamp, pnl)")

    def execute(self, sql, params=None, fetch='none'):
        cur = self.c.execute(sql.replace("%s", "?"), params or ())
        return cur.fetchone() if fetch == 'one' else cur.fetchall()


def test_reports_last_order_and_todays_symbols():
    db = _DB()
    db.c.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", [
        ("SENS", "BUY", 1, 1, "2026-12-15 10:00:00", 0),
        ("NXL", "BUY", 1, 1, "2026-12-16 09:34:52", 0),
        ("GIS", "BUY", 1, 1, "2026-12-16 09:34:59", 0),
        ("NXL", "SELL", 1, 1, "2026-12-16 09:46:07", 0),
    ])
    a = order_activity(db, date(2026, 12, 16))
    assert a["lastOrder"] == {"symbol": "NXL", "side": "SELL", "timestamp": "2026-12-16 09:46:07"}
    assert a["ordersToday"] == 3
    assert a["orderSymbolsToday"] == ["GIS", "NXL"]


def test_no_orders():
    a = order_activity(_DB(), date(2026, 12, 17))
    assert a == {"lastOrder": None, "ordersToday": 0, "orderSymbolsToday": []}
