"""Run the analytical queries in sql/queries.sql against data/f1.db.

    python src/run_queries.py            # run all queries
    python src/run_queries.py 3          # run query number 3 only
"""
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

DB = Path("data/f1.db")
QUERIES = Path("sql/queries.sql")


def load_queries():
    text = QUERIES.read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(.+)$", text, flags=re.M)
    return list(zip(parts[1::2], [p.strip() for p in parts[2::2]]))


def main() -> None:
    if not DB.exists():
        raise SystemExit("data/f1.db not found. Run: python src/to_sql.py")
    queries = load_queries()
    wanted = int(sys.argv[1]) if len(sys.argv) > 1 else None
    con = sqlite3.connect(DB)
    pd.set_option("display.width", 140)
    for i, (title, sql) in enumerate(queries, start=1):
        if wanted and i != wanted:
            continue
        print(f"\n[{i}] {title}\n" + "-" * 70)
        print(pd.read_sql_query(sql, con).to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
