"""Round-trip statistics for /api/trades/summary.

Rows come from ``db.execute(..., fetch='all')``. On PostgreSQL that is a
``RealDictCursor`` row (a dict), on SQLite a ``sqlite3.Row``. Both support
access by column name; only the SQLite one unpacks as a tuple of values.
Unpacking a dict yields its *keys*, which is how FAL-57 produced a summary of
zero trades in production. So fields are read by name, never by position.

Postgres also returns NUMERIC columns as ``Decimal``; values are coerced to
float so the arithmetic and the JSON response are plain numbers.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping


def _f(value: Any) -> float:
    return float(value) if value is not None else 0.0


def summarize_orders(rows: Iterable[Mapping[str, Any]]) -> dict:
    """FIFO-match BUY lots to SELLs per symbol; return summary stats.

    ``rows`` must be ordered by timestamp and expose ``symbol``, ``side``,
    ``quantity``, ``price`` and ``timestamp`` by name.
    """
    lots: dict[str, list[dict]] = {}
    pnls: list[float] = []

    for row in rows:
        symbol = row["symbol"]
        side = str(row["side"] or "").upper()
        quantity = _f(row["quantity"])
        price = _f(row["price"])

        if side == "BUY":
            lots.setdefault(symbol, []).append({"quantity": quantity, "price": price})
        elif side == "SELL" and lots.get(symbol):
            remaining = quantity
            proceeds = cost = 0.0
            while remaining > 0 and lots[symbol]:
                lot = lots[symbol][0]
                qty = min(lot["quantity"], remaining)
                cost += qty * lot["price"]
                proceeds += qty * price
                remaining -= qty
                lot["quantity"] -= qty
                if lot["quantity"] <= 0:
                    lots[symbol].pop(0)
            if cost > 0:
                pnls.append(proceeds - cost)

    total = len(pnls)
    winners = sum(1 for p in pnls if p > 0)
    return {
        "totalTrades": total,
        "winningTrades": winners,
        "losingTrades": total - winners,
        "winRate": (winners / total * 100) if total else 0,
        "bestTrade": max(pnls) if pnls else 0,
        "worstTrade": min(pnls) if pnls else 0,
        "totalPnL": sum(pnls),
    }
