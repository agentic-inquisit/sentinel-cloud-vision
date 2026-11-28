"""Apply migrations/*.sql in filename order, each exactly once.

    python -m serving.migrate            # uses DATABASE_URL

Used the same way locally (the `migrate` service in docker-compose.yml) and in
the cloud (the Cloud Run job in infra/serving.tf). Applied files are recorded
in the schema_migrations table.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

from serving.common import require_env

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
log = logging.getLogger("migrate")


def migrate(database_url: str, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    files = sorted(migrations_dir.glob("*.sql"))
    if not files:
        raise RuntimeError(f"no .sql files in {migrations_dir}")
    engine = create_engine(database_url)
    applied_now = []
    with engine.begin() as conn:
        # One migrator at a time, even if two instances start together.
        conn.execute(text("SELECT pg_advisory_xact_lock(727274)"))
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " filename TEXT PRIMARY KEY, applied_at TIMESTAMP NOT NULL DEFAULT now())"
        ))
        done = set(conn.execute(text("SELECT filename FROM schema_migrations")).scalars())
        for f in files:
            if f.name in done:
                continue
            log.info("applying %s", f.name)
            conn.exec_driver_sql(f.read_text())
            conn.execute(text("INSERT INTO schema_migrations (filename) VALUES (:f)"), {"f": f.name})
            applied_now.append(f.name)
    return applied_now


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    applied = migrate(require_env("DATABASE_URL"))
    log.info("applied %d migration(s): %s", len(applied), ", ".join(applied) or "none (up to date)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
