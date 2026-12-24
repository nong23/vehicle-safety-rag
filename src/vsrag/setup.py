"""First-run setup, used by `docker compose up`: python -m vsrag.setup

Loads NHTSA's data only if the database is empty, then embeds whatever is missing for the
variant the app uses. Safe to run every time: once everything is there, it takes seconds.
"""

import psycopg

from vsrag import embed
from vsrag.db import get_conn, init_schema
from vsrag.ingest import __main__ as ingest
from vsrag.pipeline import DEFAULT_CONFIG


def needs_loading(conn: psycopg.Connection) -> bool:
    """Create the schema if needed, and say whether the documents table is empty."""
    init_schema(conn)
    row = conn.execute("SELECT EXISTS (SELECT 1 FROM documents)").fetchone()
    return not (row and row[0])


def main() -> None:
    with get_conn() as conn:
        empty = needs_loading(conn)
        conn.commit()
    if empty:
        ingest.main()  # download (~90 MB) and load: only on the first run
    else:
        print("Documents already loaded; skipping the download.")
    embed.main(DEFAULT_CONFIG.variant)  # embeds only what's missing, then ensures the index


if __name__ == "__main__":
    main()
