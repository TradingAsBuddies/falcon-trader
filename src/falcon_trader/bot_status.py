"""Order activity for /api/bot/status (FAL-61).

The status reported only the quote watchlist (SPY/QQQ/AAPL by default) while
the orchestrator was buying small caps, so it described something that was
not trading. This reports what the orders table says actually happened.
"""

from __future__ import annotations

from datetime import date, timedelta


def order_activity(db, today: date) -> dict:
    """Last order, and today's order count and symbols."""
    last = db.execute(
        "SELECT symbol, side, timestamp FROM orders ORDER BY timestamp DESC LIMIT 1",
        fetch='one',
    )
    rows = db.execute(
        "SELECT symbol FROM orders WHERE timestamp >= %s AND timestamp < %s",
        (today.isoformat(), (today + timedelta(days=1)).isoformat()),
        fetch='all',
    ) or []
    symbols = sorted({r['symbol'] for r in rows})
    return {
        "lastOrder": (
            {"symbol": last['symbol'], "side": last['side'], "timestamp": str(last['timestamp'])}
            if last else None
        ),
        "ordersToday": len(rows),
        "orderSymbolsToday": symbols,
    }
