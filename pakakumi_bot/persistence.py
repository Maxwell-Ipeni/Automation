"""
Common persistence helpers with WAL mode, transaction safety,
and automatic state save on uncaught exceptions.
"""
import os
import sqlite3
import logging
import atexit
import signal
import sys

logger = logging.getLogger(__name__)

# Global list of state savers registered for atexit
_registered_savers = []


def _save_all_on_exit():
    """Called by atexit to save all registered state."""
    logger.info("Saving all registered states before exit...")
    for saver in _registered_savers:
        try:
            saver()
        except Exception as e:
            logger.warning("State save error during atexit: %s", e)


def _setup_signal_handlers():
    """Save state on SIGINT/SIGTERM before terminating."""
    def handler(signum, frame):
        logger.info("Received signal %d, saving state...", signum)
        _save_all_on_exit()
        sys.exit(0)

    try:
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
    except (ValueError, OSError):
        pass  # May fail in some environments (e.g., Windows, threads)


# Register atexit once
atexit.register(_save_all_on_exit)
_setup_signal_handlers()


def register_state_saver(save_fn):
    """Register a state save function to be called on exit."""
    _registered_savers.append(save_fn)


def get_db_connection(db_path: str):
    """Open an SQLite connection with WAL mode enabled."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def safe_write(db_path: str, table_name: str, data: dict,
              pk_column: str = "id", pk_value=1):
    """
    Atomic UPSERT into SQLite with WAL mode.
    Usage:
        safe_write("data/state.db", "quantum_state", {
            "amplitudes": "...",
            "entropy_history": "...",
        })
    """
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    try:
        with get_db_connection(db_path) as conn:
            # Build dynamic CREATE TABLE / INSERT OR REPLACE
            columns = list(data.keys())
            cols_str = ", ".join(columns)
            placeholders = ", ".join(["?"] * len(columns))
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    {pk_column} INTEGER PRIMARY KEY CHECK ({pk_column} = {pk_value}),
                    {cols_str} NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute(f"""
                INSERT OR REPLACE INTO {table_name} ({pk_column}, {cols_str})
                VALUES ({pk_value}, {placeholders})
            """, tuple(data.values()))
            conn.commit()
    except Exception as e:
        logger.warning("safe_write error on %s.%s: %s", db_path, table_name, e)


def safe_read(db_path: str, table_name: str, columns: list,
              pk_column: str = "id", pk_value=1) -> dict:
    """
    Atomic SELECT from SQLite.
    Returns dict or empty dict if no data.
    """
    try:
        with get_db_connection(db_path) as conn:
            cols_str = ", ".join(columns)
            cursor = conn.execute(
                f"SELECT {cols_str} FROM {table_name} WHERE {pk_column} = ?",
                (pk_value,),
            )
            row = cursor.fetchone()
            if row:
                return dict(zip(columns, row))
    except Exception as e:
        logger.warning("safe_read error on %s.%s: %s", db_path, table_name, e)
    return {}
