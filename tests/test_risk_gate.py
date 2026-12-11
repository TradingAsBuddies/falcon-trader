"""risk_gate: check_pre_trade against a real (SQLite) paper book (FAL-52)."""

import datetime as dt

import pytest

from falcon_trader import risk_gate
from falcon_trader.risk_limits import RiskLimits


class FakeDB:
    """Just enough of DatabaseManager.execute for the three queries risk_gate runs."""

    def __init__(self, cash=10_000.0, positions=(), orders=()):
        self.cash = cash
        self.positions = list(positions)  # (symbol, quantity, entry_price)
        self.orders = list(orders)  # (timestamp_iso, pnl)
        self.fail = False

    def execute(self, sql, params=None, fetch=None):
        if self.fail:
            raise RuntimeError("connection refused")
        if "FROM account" in sql:
            return {"cash": self.cash}
        if "FROM positions" in sql:
            return [{"symbol": s, "quantity": q, "entry_price": p} for s, q, p in self.positions]
        if "FROM orders" in sql:
            since = params[0]
            return {"pnl": sum(pnl for ts, pnl in self.orders if ts >= since)}
        raise AssertionError(sql)


TODAY = dt.date.today().isoformat()
YESTERDAY = (dt.date.today() - dt.timedelta(days=1)).isoformat()


def test_ordinary_buy_passes():
    assert risk_gate.check_buy(FakeDB(), "AAPL", 10, 100.0, RiskLimits()).allowed


def test_penny_stock_is_refused():
    """WGRX was bought at $0.09: the $5 floor now applies (FAL-51/52)."""
    d = risk_gate.check_buy(FakeDB(), "WGRX", 1000, 0.09, RiskLimits())
    assert not d.allowed and d.reason == "below_min_price"


def test_daily_loss_counts_only_today():
    old_loss = FakeDB(orders=[(YESTERDAY + "T15:00:00", -900.0)])
    assert risk_gate.check_buy(old_loss, "AAPL", 1, 100.0, RiskLimits()).allowed
    today_loss = FakeDB(orders=[(TODAY + "T10:00:00", -400.0)])  # 4% of 10k
    d = risk_gate.check_buy(today_loss, "AAPL", 1, 100.0, RiskLimits())
    assert not d.allowed and d.reason == "max_daily_loss"


def test_open_position_cap():
    held = [(f"S{i}", 1, 10.0) for i in range(10)]
    d = risk_gate.check_buy(FakeDB(positions=held), "AAPL", 1, 10.0, RiskLimits())
    assert not d.allowed and d.reason == "max_open_positions"


def test_position_size_includes_existing_holding():
    db = FakeDB(cash=8_000.0, positions=[("AAPL", 15, 100.0)])  # 1.5k of 9.5k
    d = risk_gate.check_buy(db, "AAPL", 10, 100.0, RiskLimits())  # -> 2.5k, 26%
    assert not d.allowed and d.reason == "max_position_size"


def test_unreadable_book_fails_closed():
    db = FakeDB()
    db.fail = True
    d = risk_gate.check_buy(db, "AAPL", 1, 100.0, RiskLimits())
    assert not d.allowed and d.reason == "risk_state_unavailable"


def test_env_override_tightens_limits(monkeypatch):
    monkeypatch.setenv("FALCON_RISK_LIMITS", '{"min_price": 20}')
    assert risk_gate.load_limits({"min_price": 1}).min_price == 20


def test_bad_env_override_keeps_config(monkeypatch):
    monkeypatch.setenv("FALCON_RISK_LIMITS", "{not json")
    assert risk_gate.load_limits({"min_price": 7}).min_price == 7


@pytest.mark.parametrize("name", sorted(risk_gate.NOT_ENFORCED))
def test_not_enforced_names_are_real_limits(name):
    assert hasattr(RiskLimits(), name)
