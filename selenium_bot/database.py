import sqlite3
import json
import time
import logging
from contextlib import contextmanager
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

import config

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DB_PATH
        self._init_db()

    def _init_db(self):
        with self.get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    round_id INTEGER,
                    crash_value REAL NOT NULL,
                    duration_ms REAL,
                    tick_count INTEGER,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS bets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_id INTEGER,
                    timestamp TEXT NOT NULL,
                    amount REAL NOT NULL,
                    target REAL NOT NULL,
                    actual_crash REAL,
                    outcome TEXT,
                    profit REAL,
                    balance_after REAL,
                    target_prob REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    start_balance REAL,
                    end_balance REAL,
                    bets INTEGER,
                    wins INTEGER,
                    losses INTEGER,
                    profit REAL,
                    reason TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS model_state (
                    key TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_rounds_ts ON rounds(timestamp);
                CREATE INDEX IF NOT EXISTS idx_rounds_crash ON rounds(crash_value);
                CREATE INDEX IF NOT EXISTS idx_bets_ts ON bets(timestamp);
            """)
            conn.commit()
            logger.info("Database ready: %s", self.db_path)

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def save_round(self, crash_value: float, round_id: int = None, **kw) -> int:
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO rounds (timestamp, round_id, crash_value, duration_ms, tick_count, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.now(timezone.utc).isoformat(),
                round_id,
                crash_value,
                kw.get("duration_ms"),
                kw.get("tick_count"),
                kw.get("notes", ""),
            ))
            conn.commit()
            return conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def save_bet(self, amount: float, target: float, round_id: int = None,
                 actual_crash: float = None, outcome: str = None,
                 profit: float = None, balance_after: float = None,
                 target_prob: float = None) -> int:
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO bets (round_id, timestamp, amount, target, actual_crash,
                                  outcome, profit, balance_after, target_prob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                round_id,
                datetime.now(timezone.utc).isoformat(),
                amount,
                target,
                actual_crash,
                outcome,
                profit,
                balance_after,
                target_prob,
            ))
            conn.commit()
            return conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def start_session(self, balance: float) -> int:
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO sessions (start_time, start_balance)
                VALUES (?, ?)
            """, (datetime.now(timezone.utc).isoformat(), balance))
            conn.commit()
            return conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def end_session(self, session_id: int, end_balance: float,
                    bets: int, wins: int, losses: int, reason: str):
        profit = end_balance - self._get_session_start(session_id)
        with self.get_connection() as conn:
            conn.execute("""
                UPDATE sessions SET end_time=?, end_balance=?, bets=?, wins=?,
                                    losses=?, profit=?, reason=?
                WHERE id=?
            """, (
                datetime.now(timezone.utc).isoformat(),
                end_balance, bets, wins, losses, profit, reason, session_id,
            ))
            conn.commit()

    def _get_session_start(self, session_id: int) -> float:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT start_balance FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
            return row["start_balance"] if row else 0.0

    def get_recent_crashes(self, limit: int = 100) -> List[float]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT crash_value FROM rounds ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [r["crash_value"] for r in rows]

    def save_model_state(self, state: dict):
        with self.get_connection() as conn:
            for key, value in state.items():
                conn.execute("""
                    INSERT INTO model_state (key, data_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        data_json=excluded.data_json,
                        updated_at=excluded.updated_at
                """, (key, json.dumps(value), datetime.now(timezone.utc).isoformat()))
            conn.commit()

    def load_model_state(self) -> dict:
        with self.get_connection() as conn:
            rows = conn.execute("SELECT key, data_json FROM model_state").fetchall()
            return {r["key"]: json.loads(r["data_json"]) for r in rows}

    def get_stats(self) -> dict:
        with self.get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]
            avg = conn.execute("SELECT AVG(crash_value) FROM rounds").fetchone()[0]
            max_c = conn.execute("SELECT MAX(crash_value) FROM rounds").fetchone()[0]
            row = conn.execute("""
                SELECT COUNT(*) as wins FROM bets WHERE outcome='win'
            """).fetchone()
            wins = row["wins"] if row else 0
            row = conn.execute("""
                SELECT COUNT(*) as losses FROM bets WHERE outcome='loss'
            """).fetchone()
            losses = row["losses"] if row else 0
            return {
                "rounds": total,
                "avg_crash": round(avg, 2) if avg else 0,
                "max_crash": max_c or 0,
                "wins": wins,
                "losses": losses,
                "win_rate": round(wins / (wins + losses) * 100, 1) if (wins + losses) > 0 else 0,
            }
