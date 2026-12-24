import psycopg

from vsrag.setup import needs_loading


def test_empty_database_needs_loading(conn: psycopg.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS documents CASCADE")  # rolled back after the test

    assert needs_loading(conn)  # creates the schema, then finds no documents


def test_loaded_database_skips_loading(docs: psycopg.Connection) -> None:
    assert not needs_loading(docs)
