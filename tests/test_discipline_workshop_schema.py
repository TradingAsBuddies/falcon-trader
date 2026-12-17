"""FAL-60: the discipline_workshop table exists and the route's SELECT runs."""

import sqlite3

from falcon_trader import discipline_workshop_schema as dw

ROUTE_SELECT = (
    "SELECT date, dow, discipline_result, adherence_pct, combined_r, realized_pnl, "
    "plan, tickers, goal, learned, changes, overview, submitted_to_mic, "
    "graduation_status, s3_artifact "
    "FROM discipline_workshop WHERE month=? ORDER BY date"
)


def test_sqlite_ddl_creates_a_table_the_route_can_query():
    conn = sqlite3.connect(":memory:")
    for stmt in dw.ddl(postgres=False):
        conn.execute(stmt)
    for stmt in dw.ddl(postgres=False):     # idempotent
        conn.execute(stmt)
    conn.execute(
        "INSERT INTO discipline_workshop (date, month, discipline_result, tickers, submitted_to_mic) "
        "VALUES ('2026-12-04', '2026-12', 'LOSS', '[]', 0)")
    rows = conn.execute(ROUTE_SELECT, ("2026-12",)).fetchall()
    assert len(rows) == 1 and rows[0][2] == "LOSS"
    assert conn.execute(ROUTE_SELECT, ("2026-11",)).fetchall() == []


def test_postgres_ddl_has_every_column_the_route_selects():
    sql = dw.ddl(postgres=True)[0]
    for col in dw.COLUMNS:
        assert f"\n            {col} " in sql, col
    assert "tickers JSONB" in sql and "submitted_to_mic BOOLEAN" in sql
