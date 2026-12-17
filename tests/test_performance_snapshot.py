"""FAL-59: the bot writes equity snapshots so /api/performance has data."""

from datetime import datetime, timedelta

from falcon_trader.paper_trading_bot import PaperTradingBot


class _DB:
    def __init__(self, cash=1000.0, positions=()):
        self.cash = cash
        self.positions = list(positions)
        self.inserts = []

    def execute(self, sql, params=None, fetch='none'):
        if "FROM account" in sql:
            return {"cash": self.cash}
        if "FROM positions" in sql:
            return self.positions
        if sql.strip().startswith("INSERT INTO performance"):
            self.inserts.append(params)
            return 1
        raise AssertionError(sql)


def _bot(db):
    bot = PaperTradingBot.__new__(PaperTradingBot)   # skip network/DB init
    bot.db = db
    return bot


def test_snapshot_values_positions_at_marks_and_falls_back_to_cost():
    db = _DB(cash=1000.0, positions=[
        {"symbol": "AAA", "quantity": 10, "entry_price": 5.0},
        {"symbol": "BBB", "quantity": 4, "entry_price": 20.0},
    ])
    bot = _bot(db)
    t = datetime(2026, 12, 17, 10, 0)
    assert bot.maybe_record_performance({"AAA": 6.0}, now=t) is True
    ts, total, cash, pv = db.inserts[0]
    assert ts == t.isoformat()
    assert pv == 10 * 6.0 + 4 * 20.0
    assert cash == 1000.0 and total == 1000.0 + pv


def test_snapshots_are_throttled():
    db = _DB()
    bot = _bot(db)
    t = datetime(2026, 12, 17, 10, 0)
    assert bot.maybe_record_performance(now=t)
    assert not bot.maybe_record_performance(now=t + timedelta(seconds=60))
    assert bot.maybe_record_performance(
        now=t + timedelta(seconds=PaperTradingBot.PERF_SNAPSHOT_SECONDS))
    assert len(db.inserts) == 2


def test_no_account_row_writes_nothing():
    db = _DB()
    db.execute = lambda sql, params=None, fetch='none': None
    assert _bot(db).maybe_record_performance() is False
