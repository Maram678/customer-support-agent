"""Sample customer and order records, plus SQLite storage for tickets."""

import json
import sqlite3
from contextlib import closing
from functools import lru_cache

from app import config


@lru_cache
def load_records(name):
    """Load a sample data file such as 'customers' or 'orders'."""
    path = config.SAMPLE_DATA_PATH / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def find_record(name, record_id):
    """Look up a record by ID, ignoring case and surrounding spaces."""
    return load_records(name).get(record_id.strip().upper())


def _connect():
    config.TICKETS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.TICKETS_DB_PATH)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            issue TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Open',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    return connection


def add_ticket(customer_id, issue):
    """Save a ticket and return its ID, for example 'T001'."""
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO tickets (customer_id, issue) VALUES (?, ?)", (customer_id, issue)
        )
        return f"T{cursor.lastrowid:03d}"
