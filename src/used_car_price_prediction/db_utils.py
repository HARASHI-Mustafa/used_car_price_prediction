import sqlite3
from contextlib import contextmanager

from .settings import DB_PATH, ensure_runtime_dirs


@contextmanager
def db_connection():
    ensure_runtime_dirs()
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()
