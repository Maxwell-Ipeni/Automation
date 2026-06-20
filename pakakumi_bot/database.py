import sqlite3
import json
import time
import logging
import os
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Tuple

import config

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.join(config.BASE_DIR, "pakakumi.db")
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.executescript("""
                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    round_id INTEGER,
                    crash_value REAL NOT NULL,
                    duration_ms REAL,
                    tick_count INTEGER,
                    max_multiplier REAL,
                    regime TEXT,
                    regime_confidence REAL,
                    entry_score INTEGER,
                    action TEXT,
                    fusion_confidence REAL,
                    qs_confidence REAL,
                    qs_coherence REAL,
                    qs_momentum REAL,
                    qs_regime_bias REAL,
                    recommended_target REAL,
                    best_target REAL,
                    chi2_p_value REAL,
                    chi2_rejected INTEGER,
                    streak_anomalous INTEGER,
                    consecutive_losses_before INTEGER,
                    consecutive_wins_before INTEGER,
                    would_win_at_1_10 INTEGER,
                    would_win_at_1_20 INTEGER,
                    would_win_at_1_42 INTEGER,
                    would_win_at_1_80 INTEGER,
                    would_win_at_best_target INTEGER,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_rounds_timestamp ON rounds(timestamp);
                CREATE INDEX IF NOT EXISTS idx_rounds_crash ON rounds(crash_value);
                CREATE INDEX IF NOT EXISTS idx_rounds_regime ON rounds(regime);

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
                    model_version TEXT,
                    prediction_p_win REAL,
                    prediction_ev REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (round_id) REFERENCES rounds(id)
                );

                CREATE INDEX IF NOT EXISTS idx_bets_timestamp ON bets(timestamp);
                CREATE INDEX IF NOT EXISTS idx_bets_outcome ON bets(outcome);

                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT UNIQUE NOT NULL,
                    description TEXT,
                    training_rounds INTEGER,
                    accuracy REAL,
                    win_rate_at_1_20 REAL,
                    win_rate_at_1_42 REAL,
                    win_rate_at_1_80 REAL,
                    avg_profit_per_round REAL,
                    feature_names TEXT,
                    hyperparameters TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_id INTEGER,
                    model_version TEXT,
                    target REAL NOT NULL,
                    predicted_p_win REAL NOT NULL,
                    predicted_ev REAL,
                    features_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (round_id) REFERENCES rounds(id)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    starting_balance REAL,
                    ending_balance REAL,
                    total_bets INTEGER,
                    wins INTEGER,
                    losses INTEGER,
                    win_rate REAL,
                    total_profit REAL,
                    max_drawdown REAL,
                    final_tier TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS auto_tune_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    adjustment_type TEXT,
                    parameter TEXT,
                    old_value REAL,
                    new_value REAL,
                    reason TEXT,
                    result_win_rate REAL,
                    result_profit REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS market_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_id INTEGER,
                    timestamp TEXT NOT NULL,
                    crash_lag_1 REAL,
                    crash_lag_2 REAL,
                    crash_lag_3 REAL,
                    crash_lag_5 REAL,
                    crash_lag_10 REAL,
                    crash_lag_20 REAL,
                    crash_mean_5 REAL,
                    crash_mean_20 REAL,
                    crash_std_5 REAL,
                    crash_std_20 REAL,
                    crash_min_20 REAL,
                    crash_max_20 REAL,
                    regime_bearish_p REAL,
                    regime_bullish_p REAL,
                    regime_neutral_p REAL,
                    regime_volatile_p REAL,
                    streak_length INTEGER,
                    low_crash_count_5 REAL,
                    high_crash_count_5 REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (round_id) REFERENCES rounds(id)
                );
            """)
            conn.commit()

            # Migration: Add new columns if they don't exist
            cursor.execute("PRAGMA table_info(rounds)")
            existing_cols = [row[1] for row in cursor.fetchall()]
            if 'tick_deltas' not in existing_cols:
                cursor.execute("ALTER TABLE rounds ADD COLUMN tick_deltas TEXT")
            if 'cashout_count' not in existing_cols:
                cursor.execute("ALTER TABLE rounds ADD COLUMN cashout_count INTEGER DEFAULT 0")
            if 'first_profit_delta_ms' not in existing_cols:
                cursor.execute("ALTER TABLE rounds ADD COLUMN first_profit_delta_ms REAL DEFAULT 0")
            conn.commit()

            logger.info("Database initialized at %s", self.db_path)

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

    def record_round(self, round_data: Dict[str, Any]) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Serialize tick_deltas to JSON string
            tick_deltas = round_data.get('tick_deltas')
            tick_deltas_json = json.dumps(tick_deltas) if tick_deltas is not None else None
            cursor.execute("""
                INSERT INTO rounds (
                    timestamp, round_id, crash_value, duration_ms, tick_count,
                    max_multiplier, regime, regime_confidence, entry_score, action,
                    fusion_confidence, qs_confidence, qs_coherence, qs_momentum,
                    qs_regime_bias, recommended_target, best_target, chi2_p_value,
                    chi2_rejected, streak_anomalous, consecutive_losses_before,
                    consecutive_wins_before, would_win_at_1_10, would_win_at_1_20,
                    would_win_at_1_42, would_win_at_1_80, would_win_at_best_target, notes,
                    tick_deltas, cashout_count, first_profit_delta_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                round_data.get('timestamp', datetime.utcnow().isoformat()),
                round_data.get('round_id'),
                round_data.get('final_crash', 0),
                round_data.get('duration_ms'),
                round_data.get('tick_count', 0),
                round_data.get('max_multiplier', 0),
                round_data.get('market_regime', ''),
                round_data.get('regime_confidence', 0),
                round_data.get('entry_score', 0),
                round_data.get('action', ''),
                round_data.get('fusion_confidence', 0),
                round_data.get('qs_confidence', 0),
                round_data.get('qs_coherence', 0),
                round_data.get('qs_momentum', 0),
                round_data.get('qs_regime_bias', 0),
                round_data.get('recommended_target', 0),
                round_data.get('best_target', 0),
                round_data.get('chi2_p_value'),
                1 if round_data.get('chi2_rejected') else 0,
                1 if round_data.get('streak_anomalous') else 0,
                round_data.get('consecutive_losses_before', 0),
                round_data.get('consecutive_wins_before', 0),
                1 if round_data.get('would_win_at_1_10') else 0,
                1 if round_data.get('would_win_at_1_20') else 0,
                1 if round_data.get('would_win_at_1_42') else 0,
                1 if round_data.get('would_win_at_1_80') else 0,
                1 if round_data.get('would_win_at_best_target') else 0,
                round_data.get('notes', ''),
                tick_deltas_json,
                round_data.get('cashout_count', 0),
                round_data.get('first_profit_delta_ms', 0),
            ))
            conn.commit()
            return cursor.lastrowid

    def record_bet(self, bet_data: Dict[str, Any]) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO bets (
                    round_id, timestamp, amount, target, actual_crash,
                    outcome, profit, balance_after, model_version,
                    prediction_p_win, prediction_ev
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                bet_data.get('round_id'),
                bet_data.get('timestamp', datetime.utcnow().isoformat()),
                bet_data.get('amount', 0),
                bet_data.get('target', 0),
                bet_data.get('actual_crash', 0),
                bet_data.get('outcome', ''),
                bet_data.get('profit', 0),
                bet_data.get('balance_after', 0),
                bet_data.get('model_version', ''),
                bet_data.get('prediction_p_win', 0),
                bet_data.get('prediction_ev', 0)
            ))
            conn.commit()
            return cursor.lastrowid

    def get_recent_rounds(self, limit: int = 100) -> List[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM rounds ORDER BY id DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_crash_sequence(self, limit: int = 50) -> List[float]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT crash_value FROM rounds ORDER BY id DESC LIMIT ?
            """, (limit,))
            return [row['crash_value'] for row in cursor.fetchall()]

    def get_all_crashes_chronological(self, limit: int = 10000) -> List[float]:
        """Get crash values in chronological order for model training."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT crash_value FROM rounds ORDER BY id ASC LIMIT ?
            """, (limit,))
            return [row['crash_value'] for row in cursor.fetchall()]

    def get_round_features_for_training(self, limit: int = 5000) -> List[Dict]:
        """Get round data with all features for model training."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, crash_value, duration_ms, tick_count, max_multiplier,
                       regime, regime_confidence, fusion_confidence,
                       qs_confidence, qs_coherence, qs_momentum, qs_regime_bias,
                       recommended_target, best_target, chi2_p_value, chi2_rejected,
                       streak_anomalous, consecutive_losses_before, consecutive_wins_before,
                       would_win_at_1_10, would_win_at_1_20, would_win_at_1_42,
                       would_win_at_1_80, would_win_at_best_target,
                       tick_deltas, cashout_count, first_profit_delta_ms
                FROM rounds ORDER BY id ASC LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            result = []
            for row in rows:
                d = dict(row)
                if d.get('tick_deltas'):
                    import json
                    try:
                        d['tick_deltas'] = json.loads(d['tick_deltas'])
                    except:
                        d['tick_deltas'] = []
                else:
                    d['tick_deltas'] = []
                result.append(d)
            return result

    def get_latest_rounds(self, limit: int = 100) -> List[Dict]:
        """Get recent rounds in reverse chronological order (for DOM preload replacement)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM rounds ORDER BY id DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_bet_history(self, limit: int = 100) -> List[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM bets ORDER BY id DESC LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_win_rate(self, target: float = 1.42, limit: int = 100) -> Tuple[float, int, int]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT would_win_at_1_20, would_win_at_1_42, would_win_at_1_80
                FROM rounds ORDER BY id DESC LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            if not rows:
                return 0.0, 0, 0

            wins = 0
            total = len(rows)
            for row in rows:
                if target <= 1.20 and row['would_win_at_1_20']:
                    wins += 1
                elif target <= 1.42 and row['would_win_at_1_42']:
                    wins += 1
                elif target <= 1.80 and row['would_win_at_1_80']:
                    wins += 1
                elif target <= 2.0 and row['would_win_at_1_80']:
                    wins += 1

            return wins / total if total > 0 else 0.0, wins, total

    def get_round_count(self) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as cnt FROM rounds")
            return cursor.fetchone()['cnt']

    def save_model_version(self, model_data: Dict[str, Any]) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO model_versions (
                    version, description, training_rounds, accuracy,
                    win_rate_at_1_20, win_rate_at_1_42, win_rate_at_1_80,
                    avg_profit_per_round, feature_names, hyperparameters
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model_data.get('version', f"v_{int(time.time())}"),
                model_data.get('description', ''),
                model_data.get('training_rounds', 0),
                model_data.get('accuracy', 0),
                model_data.get('win_rate_at_1_20', 0),
                model_data.get('win_rate_at_1_42', 0),
                model_data.get('win_rate_at_1_80', 0),
                model_data.get('avg_profit_per_round', 0),
                json.dumps(model_data.get('feature_names', [])),
                json.dumps(model_data.get('hyperparameters', {}))
            ))
            conn.commit()
            return cursor.lastrowid

    def get_latest_model(self) -> Optional[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM model_versions ORDER BY id DESC LIMIT 1
            """)
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_statistics(self, days: int = 7) -> Dict[str, Any]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    COUNT(*) as total_rounds,
                    AVG(crash_value) as avg_crash,
                    MIN(crash_value) as min_crash,
                    MAX(crash_value) as max_crash,
                    SUM(CASE WHEN crash_value < 1.20 THEN 1 ELSE 0 END) as bust_under_1_20,
                    SUM(CASE WHEN crash_value >= 1.20 AND crash_value < 1.42 THEN 1 ELSE 0 END) as range_1_20_1_42,
                    SUM(CASE WHEN crash_value >= 1.42 AND crash_value < 2.00 THEN 1 ELSE 0 END) as range_1_42_2_00,
                    SUM(CASE WHEN crash_value >= 2.00 THEN 1 ELSE 0 END) as above_2_00
                FROM rounds
                WHERE timestamp >= datetime('now', '-' || ? || ' days')
            """, (days,))
            row = cursor.fetchone()
            return dict(row) if row else {}

    def record_prediction(self, pred_data: Dict[str, Any]) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO predictions (
                    round_id, model_version, target, predicted_p_win,
                    predicted_ev, features_json
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                pred_data.get('round_id'),
                pred_data.get('model_version', ''),
                pred_data.get('target', 0),
                pred_data.get('predicted_p_win', 0),
                pred_data.get('predicted_ev', 0),
                json.dumps(pred_data.get('features', {}))
            ))
            conn.commit()
            return cursor.lastrowid


db = Database()