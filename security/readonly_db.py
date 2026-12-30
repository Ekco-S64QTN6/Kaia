"""Read the gate's databases without write access. Standard library only."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path


def read_only_db(path, timeout: float = 1.0):
    """Close on every exit path and never create a missing database.

    The event database is in WAL mode. A reader who may not write to its
    directory needs the -wal and -shm files to be there already, and SQLite
    removes them when the last connection closes. The gate therefore keeps one
    open (db.hold_open). With no gate, and nothing waiting in the WAL, the main
    file is complete and at rest and can be read as it is. A WAL that still
    holds events is an error, never an answer that leaves them out.
    """
    uri = Path(path).absolute().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    try:
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    except sqlite3.OperationalError:
        conn.close()
        try:
            waiting = os.path.getsize(f"{path}-wal")
        except FileNotFoundError:
            waiting = 0
        if waiting or not os.path.exists(path):
            raise
        conn = sqlite3.connect(uri + "&immutable=1", uri=True, timeout=timeout)
    except BaseException:
        conn.close()
        raise
    return closing(conn)
