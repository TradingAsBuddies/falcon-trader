"""DDL for the discipline_workshop mirror table (FAL-60).

/api/discipline-workshop/<month> reads this table; nothing created it, so the
endpoint returned 500 "relation does not exist" on every deployment.
"""

COLUMNS = (
    "date", "month", "dow", "discipline_result", "adherence_pct", "combined_r",
    "realized_pnl", "plan", "tickers", "goal", "learned", "changes", "overview",
    "submitted_to_mic", "graduation_status", "s3_artifact",
)


def ddl(postgres: bool) -> list:
    json_t, bool_t = ("JSONB", "BOOLEAN") if postgres else ("TEXT", "INTEGER")
    return [
        f"""CREATE TABLE IF NOT EXISTS discipline_workshop (
            date DATE PRIMARY KEY,
            month TEXT NOT NULL,
            dow TEXT,
            discipline_result TEXT,
            adherence_pct NUMERIC,
            combined_r NUMERIC,
            realized_pnl NUMERIC,
            plan TEXT,
            tickers {json_t},
            goal TEXT,
            learned TEXT,
            changes TEXT,
            overview TEXT,
            submitted_to_mic {bool_t},
            graduation_status TEXT,
            s3_artifact TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
        "CREATE INDEX IF NOT EXISTS discipline_workshop_month ON discipline_workshop (month)",
    ]
