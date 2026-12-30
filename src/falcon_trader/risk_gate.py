"""Pre-trade limits, enforced on every buy path (FAL-52).

risk_limits.check_pre_trade defines the daily-loss, open-position, position-size,
gross-exposure and minimum-price limits, but until now no order path called it.
This module is the adapter between that pure function and the paper book in the
platform database, so both buy paths -- PaperTradingBot.place_order and
BaseEngine.execute_buy -- can run the same check with one line each.

Book values come from the database alone, with no quote calls:

* positions are valued at their entry price (cost basis), so the check is fast
  and cannot be skipped because a quote failed;
* the day's P&L is the realized P&L of today's orders. Unrealized losses are
  not counted, so the daily-loss halt trips on closed trades only.

Two limits are not enforced yet, and ``NOT_ENFORCED`` says so for the risk panel:
``min_dollar_volume`` (no average-volume input on these paths) and
``max_day_trades`` (no rolling day-trade count is kept).

If the book cannot be read, the buy is refused (fail closed): a limit that
silently passes when its inputs are missing is the bug this module fixes.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from typing import Any, Dict, List, Mapping, Optional

from falcon_trader.risk_limits import RiskDecision, RiskLimits, check_pre_trade

logger = logging.getLogger(__name__)

#: Limits in RiskLimits that these paths cannot check yet, and why.
NOT_ENFORCED = {
    "min_dollar_volume": "no average dollar volume is available on the order paths",
    "max_day_trades": "no rolling day-trade count is kept",
}


def load_limits(config: Optional[Mapping] = None) -> RiskLimits:
    """RiskLimits from config, overridden by FALCON_RISK_LIMITS (a JSON object).

    The environment wins so an operator can tighten a limit without a rebuild.
    A malformed FALCON_RISK_LIMITS is logged and ignored, not fatal: the
    defaults are the safe values.
    """
    merged: Dict[str, Any] = dict(config or {})
    raw = os.getenv("FALCON_RISK_LIMITS")
    if raw:
        try:
            override = json.loads(raw)
            if isinstance(override, dict):
                merged.update(override)
            else:
                logger.error("FALCON_RISK_LIMITS is not a JSON object; ignored")
        except ValueError as exc:
            logger.error("FALCON_RISK_LIMITS is not valid JSON (%s); ignored", exc)
    return RiskLimits.from_config(merged)


def _rows(result) -> List[Mapping]:
    return list(result or [])


def book_snapshot(db, today: Optional[_dt.date] = None) -> Dict[str, Any]:
    """Cash, open positions, cost-basis exposure and today's realized P&L."""
    today = today or _dt.date.today()
    account = db.execute("SELECT cash FROM account LIMIT 1", fetch="one")
    cash = float(account["cash"]) if account else 0.0

    positions = [
        {
            "symbol": str(p["symbol"]).upper(),
            "quantity": float(p["quantity"]),
            "avgPrice": float(p["entry_price"] or 0),
        }
        for p in _rows(db.execute(
            "SELECT symbol, quantity, entry_price FROM positions WHERE quantity > 0",
            fetch="all",
        ))
    ]
    positions_value = sum(p["quantity"] * p["avgPrice"] for p in positions)

    pnl_row = db.execute(
        "SELECT COALESCE(SUM(pnl), 0) AS pnl FROM orders WHERE timestamp >= %s",
        (today.isoformat(),),
        fetch="one",
    )
    daily_pnl = float(pnl_row["pnl"]) if pnl_row and pnl_row["pnl"] is not None else 0.0

    return {
        "cash": cash,
        "open_positions": positions,
        "positions_value": positions_value,
        "total_value": cash + positions_value,
        "daily_pnl": daily_pnl,
    }


def check_buy(db, symbol: str, quantity: int, price: float,
              limits: Optional[RiskLimits] = None) -> RiskDecision:
    """Run check_pre_trade for a buy against the current paper book.

    The kill switch is not consulted here: both callers check it first, and
    a second read could disagree with the first within one order.
    """
    limits = limits or load_limits()
    try:
        book = book_snapshot(db)
    except Exception as exc:  # noqa: BLE001 - any failure to read the book blocks
        logger.error("Risk gate could not read the book: %s", exc)
        return RiskDecision.block(
            "risk_state_unavailable",
            f"Could not read the account to check risk limits: {exc}",
        )
    return check_pre_trade(
        symbol=symbol,
        side="buy",
        quantity=int(quantity),
        price=float(price),
        limits=limits,
        total_value=book["total_value"],
        cash=book["cash"],
        open_positions=book["open_positions"],
        positions_value=book["positions_value"],
        daily_pnl=book["daily_pnl"],
    )
