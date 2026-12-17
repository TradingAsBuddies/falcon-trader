"""Query building for /api/trades and its monthly rollup (FAL-62).

/api/trades used to be ``ORDER BY timestamp DESC LIMIT 50`` with no
parameters, so nothing older than the last 50 orders was reachable and no
month could be reviewed from the API. This adds an optional date window and
a bounded limit, keeping the old behaviour (latest 50) as the default.

Parsing is kept out of the Flask handler so it can be tested without a
database or an app.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Optional, Tuple

DEFAULT_LIMIT = 50
MAX_LIMIT = 10_000


class QueryError(ValueError):
    """A bad query-string value; the handler maps it to HTTP 400."""


def _parse_date(name: str, value: Optional[str]) -> Optional[date]:
    if value in (None, ""):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise QueryError(f"{name} must be YYYY-MM-DD")


def build_trades_query(args: Mapping[str, Any]) -> Tuple[str, tuple]:
    """Return ``(sql, params)`` for the orders list.

    ``start`` and ``end`` are inclusive calendar dates. ``limit`` defaults to
    50 and is capped at 10,000. ``order`` is ``desc`` (default) or ``asc``.
    """
    start = _parse_date("start", args.get("start"))
    end = _parse_date("end", args.get("end"))
    if start and end and start > end:
        raise QueryError("start must be on or before end")

    raw_limit = args.get("limit")
    try:
        limit = DEFAULT_LIMIT if raw_limit in (None, "") else int(raw_limit)
    except (TypeError, ValueError):
        raise QueryError("limit must be an integer")
    if limit < 1:
        raise QueryError("limit must be at least 1")
    limit = min(limit, MAX_LIMIT)

    order = str(args.get("order") or "desc").lower()
    if order not in ("asc", "desc"):
        raise QueryError("order must be asc or desc")

    where, params = [], []
    if start:
        where.append("timestamp >= %s")
        params.append(start.isoformat())
    if end:
        where.append("timestamp < %s")
        params.append((end + timedelta(days=1)).isoformat())

    sql = "SELECT symbol, side, quantity, price, timestamp, pnl FROM orders"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += f" ORDER BY timestamp {order.upper()} LIMIT {limit}"
    return sql, tuple(params)


def monthly_rollup(trades: Iterable[Mapping[str, Any]]) -> list:
    """Group closed trades (SELL rows) by ``YYYY-MM`` of their timestamp.

    Uses the ``pnl`` recorded on each SELL. Returns months oldest first.
    """
    months: "OrderedDict[str, dict]" = OrderedDict()
    for t in sorted(trades, key=lambda t: str(t.get("timestamp") or "")):
        if str(t.get("side") or "").upper() != "SELL" or not t.get("timestamp"):
            continue
        pnl = float(t.get("pnl") or 0)
        m = months.setdefault(str(t["timestamp"])[:7], {
            "closed": 0, "winners": 0, "losers": 0, "netPnl": 0.0,
            "bestTrade": None, "worstTrade": None,
        })
        m["closed"] += 1
        m["winners"] += pnl > 0
        m["losers"] += pnl < 0
        m["netPnl"] += pnl
        m["bestTrade"] = pnl if m["bestTrade"] is None else max(m["bestTrade"], pnl)
        m["worstTrade"] = pnl if m["worstTrade"] is None else min(m["worstTrade"], pnl)

    out = []
    for month, m in months.items():
        m["netPnl"] = round(m["netPnl"], 2)
        m["winRate"] = round(m["winners"] / m["closed"] * 100, 1) if m["closed"] else 0
        out.append({"month": month, **m})
    return out
