"""Stored timestamps reach the browser marked as UTC.

dashboard_server imports a live DB manager at import time, so the helper is
pulled out of the source and run on its own.
"""
import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "falcon_trader" / "dashboard_server.py"


def _load_helper():
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_utc_iso")
    ns = {"datetime": datetime, "timezone": timezone}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns["_utc_iso"]


def test_naive_timestamp_is_marked_utc():
    utc_iso = _load_helper()
    out = utc_iso(datetime(2026, 12, 18, 18, 53, 26))
    assert out == "2026-12-18T18:53:26+00:00"
    # 18:53 UTC is 1:53 PM ET, inside the session -- not 6:53 PM.
    parsed = datetime.fromisoformat(out).astimezone(timezone(timedelta(hours=-5)))
    assert parsed.hour == 13


def test_aware_timestamp_keeps_its_zone_and_none_passes_through():
    utc_iso = _load_helper()
    et = timezone(timedelta(hours=-5))
    assert utc_iso(datetime(2026, 12, 18, 13, 53, tzinfo=et)).endswith("-05:00")
    assert utc_iso(None) is None


def test_trade_tables_use_the_helper():
    src = SRC.read_text()
    assert "str(row['timestamp'])" not in src
    assert src.count("_utc_iso(row['timestamp'])") == 3
