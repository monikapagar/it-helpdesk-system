"""SQLite storage for tickets."""
import sqlite3
from contextlib import closing

import pandas as pd

PATH = "helpdesk.db"
STATUSES = ["Open", "Pending", "Resolved"]

def _run(sql, params=()):
    with closing(sqlite3.connect(PATH)) as con, con:
        return con.execute(sql, params).lastrowid

def init():
    _run("""CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL, description TEXT NOT NULL,
        category TEXT, priority TEXT,
        status TEXT DEFAULT 'Open',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

def add(title, description, category, priority):
    return _run("INSERT INTO tickets (title, description, category, priority) "
                "VALUES (?, ?, ?, ?)", (title, description, category, priority))

def set_status(ticket_id, status):
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")
    _run("UPDATE tickets SET status = ? WHERE id = ?", (status, ticket_id))

def all_tickets():
    with closing(sqlite3.connect(PATH)) as con:
        return pd.read_sql("SELECT * FROM tickets ORDER BY id DESC", con)
