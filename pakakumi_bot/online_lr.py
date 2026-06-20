"""
Online Logistic Regression for crash point prediction.
SGDClassifier with warm_start=True for incremental online learning.
One model per target in TARGET_GRID.
"""
import numpy as np
import sqlite3
import os
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


REGIMES = ["bullish", "bearish", "neutral", "volatile"]


class OnlineLR:
    """
    Online Logistic Regression predictor.
    Trains one SGDClassifier per target per regime on crash history features.
    Predicts P(crash >= target) for each target, using regime-specific models.
    """

    FEATURE_DIM = 23

    def __init__(
        self,
        targets: List[float],
        db_path: str = "data/online_lr.db",
        min_samples: int = 40,
        flush_threshold: int = 50,
    ):
        self.targets = sorted(targets)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_samples = min_samples

        self.models: Dict[float, SGDClassifier] = {}
        self.scalers: Dict[float, StandardScaler] = {}
        self._sample_counts: Dict[float, int] = {t: 0 for t in self.targets}

        self._regime_models: Dict[str, Dict[float, SGDClassifier]] = {
            r: {} for r in REGIMES
        }
        self._regime_scalers: Dict[str, Dict[float, StandardScaler]] = {
            r: {} for r in REGIMES
        }
        self._regime_sample_counts: Dict[str, Dict[float, int]] = {
            r: {t: 0 for t in self.targets} for r in REGIMES
        }

        self._save_buffer: Dict[float, tuple] = {}
        self._flush_counter = 0
        self._flush_threshold = flush_threshold
        self._save_lock = threading.Lock()

        self._init_db()
        self._load_or_init_models()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS lr_models (
                    target REAL PRIMARY KEY,
                    coefficients BLOB,
                    intercept BLOB,
                    scaler_mean BLOB,
                    scaler_scale BLOB,
                    sample_count INTEGER,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS lr_training_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target REAL NOT NULL,
                    won INTEGER NOT NULL,
                    features BLOB,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def _load_or_init_models(self):
        for t in self.targets:
            self.models[t] = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=0.0001,
                warm_start=True,
                random_state=42,
                max_iter=1,
            )
            self.scalers[t] = StandardScaler()
            self._sample_counts[t] = 0

        for r in REGIMES:
            for t in self.targets:
                self._regime_models[r][t] = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=0.0001,
                    warm_start=True,
                    random_state=42,
                    max_iter=1,
                )
                self._regime_scalers[r][t] = StandardScaler()
                self._regime_sample_counts[r][t] = 0

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                cursor = conn.execute(
                    "SELECT target, coefficients, intercept, scaler_mean, scaler_scale, sample_count FROM lr_models"
                )
                for row in cursor.fetchall():
                    target = row[0]
                    if target not in self.models:
                        continue
                    coef = np.frombuffer(row[1]).reshape(1, -1)
                    intercept = np.frombuffer(row[2]).reshape(1,)
                    scaler_mean = np.frombuffer(row[3])
                    scaler_scale = np.frombuffer(row[4])
                    if scaler_mean.shape[0] != self.FEATURE_DIM:
                        logger.warning(f"Scaler dim mismatch for target {target}: saved={scaler_mean.shape[0]}, expected={self.FEATURE_DIM}. Reinitializing.")
                        self.scalers[target] = StandardScaler()
                        self.models[target] = SGDClassifier(
                            loss="log_loss",
                            alpha=0.0001,
                            penalty="l2",
                            warm_start=True,
                            random_state=42,
                            max_iter=1,
                        )
                        self._sample_counts[target] = 0
                        continue
                    self.models[target].coef_ = coef
                    self.models[target].intercept_ = intercept
                    self.scalers[target].mean_ = scaler_mean
                    self.scalers[target].scale_ = scaler_scale
                    self._sample_counts[target] = row[5]
            logger.info(f"Loaded {len(self.models)} LR models from DB")
        except Exception as e:
            logger.warning(f"Could not load LR models from DB: {e}, starting fresh")

    def _extract_features(
        self,
        crash_history: List[float],
        tick_deltas: List[float],
        regime: str,
        regime_conf: float,
        qs_conf: float,
        qs_momentum: float,
        qs_coherence: float,
        consecutive_wins: int,
        consecutive_losses: int,
        balance_ratio: float,
    ) -> np.ndarray:
        """Extract feature vector for LR model."""
        feats = []

        if len(crash_history) < 5:
            feats.extend([1.0] * 12)
        else:
            recent5 = crash_history[-5:]
            recent10 = crash_history[-10:]
            recent20 = crash_history[-20:] if len(crash_history) >= 20 else crash_history

            feats.append(np.mean(recent5))
            feats.append(np.std(recent5) if len(recent5) > 1 else 0.0)
            feats.append(np.max(recent5))
            feats.append(np.min(recent5))
            feats.append(np.mean(recent10))
            feats.append(np.std(recent10) if len(recent10) > 1 else 0.0)
            feats.append(np.mean(recent20))
            feats.append(np.std(recent20) if len(recent20) > 1 else 0.0)
            feats.append(recent5[-1])
            feats.append(recent10[-1] if len(recent10) >= 10 else recent5[-1])
            feats.append(sum(1 for c in recent20 if c >= 2.0) / len(recent20) if recent20 else 0.0)
            feats.append(sum(1 for c in recent20 if c <= 1.1) / len(recent20) if recent20 else 0.0)

        if len(tick_deltas) < 3:
            feats.extend([0.0, 0.0, 0.0])
        else:
            feats.append(np.mean(tick_deltas[-3:]))
            feats.append(np.min(tick_deltas[-3:]))
            feats.append(np.max(tick_deltas[-3:]))

        regime_map = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0, "volatile": -0.5}
        feats.append(regime_map.get(regime, 0.0))
        feats.append(regime_conf)
        feats.append(qs_conf)
        feats.append(qs_momentum)
        feats.append(qs_coherence)
        feats.append(float(consecutive_wins))
        feats.append(float(consecutive_losses))
        feats.append(balance_ratio)

        arr = np.array(feats, dtype=np.float64)
        if arr.shape[0] < self.FEATURE_DIM:
            arr = np.pad(arr, (0, self.FEATURE_DIM - arr.shape[0]), constant_values=0.0)
        elif arr.shape[0] > self.FEATURE_DIM:
            arr = arr[:self.FEATURE_DIM]
        return arr

    def _theoretical_p(self, target: float) -> float:
        """Theoretical win probability at target (with house edge)."""
        return 0.99 / target

    def evaluate(
        self,
        crash_history: List[float],
        tick_deltas: List[float],
        regime: str,
        regime_conf: float,
        qs_conf: float,
        qs_momentum: float,
        qs_coherence: float,
        consecutive_wins: int,
        consecutive_losses: int,
        balance_ratio: float,
    ) -> Dict[float, Tuple[float, float]]:
        """
        Evaluate P(crash >= target) for all targets using regime-specific LR models.
        Falls back to theoretical probability if model has < min_samples.
        Falls back to global model if regime-specific model is not ready.
        """
        if len(crash_history) < 10:
            return {
                t: (self._theoretical_p(t), 0.0) for t in self.targets
            }

        features = self._extract_features(
            crash_history, tick_deltas, regime, regime_conf,
            qs_conf, qs_momentum, qs_coherence,
            consecutive_wins, consecutive_losses, balance_ratio,
        )

        results = {}
        reg = regime if regime in REGIMES else "neutral"
        reg_sample_count = self._regime_sample_counts[reg]

        for t in self.targets:
            n_reg = reg_sample_count.get(t, 0)
            n_global = self._sample_counts[t]

            use_regime = n_reg >= self.min_samples
            use_global = n_global >= self.min_samples

            if not use_regime and not use_global:
                results[t] = (self._theoretical_p(t), 0.0)
                continue

            try:
                X = features.reshape(1, -1)
                if use_regime:
                    scaler = self._regime_scalers[reg][t]
                    model = self._regime_models[reg][t]
                    if not hasattr(scaler, 'mean_'):
                        scaler.fit(X)
                    lr_prob = float(model.predict_proba(scaler.transform(X))[0, 1])
                else:
                    scaler = self.scalers[t]
                    if not hasattr(scaler, 'mean_'):
                        scaler.fit(X)
                    X_scaled = scaler.transform(X)
                    lr_prob = float(self.models[t].predict_proba(X_scaled)[0, 1])
                lr_prob = max(0.01, min(0.99, lr_prob))
            except Exception as e:
                logger.warning(f"LR evaluate error for target {t}: {e}")
                lr_prob = self._theoretical_p(t)

            theo_p = self._theoretical_p(t)

            # Confidence-weighted blend: LR weight = n / min_samples for 0 < n < min_samples
            use_target_count = max(self._sample_counts.get(t, 0), 0)
            if 0 < use_target_count < self.min_samples:
                lr_weight = use_target_count / self.min_samples
                lr_prob = lr_weight * lr_prob + (1 - lr_weight) * theo_p

            edge = lr_prob - theo_p
            results[t] = (lr_prob, edge)

        return results

    def fit_target(
        self,
        target: float,
        features: np.ndarray,
        won: bool,
        regime: str = "neutral",
    ) -> None:
        """Online update: fit one round for a specific target in the specified regime."""
        if target not in self.models:
            return

        reg = regime if regime in REGIMES else "neutral"

        try:
            X = features.reshape(1, -1)

            if self._sample_counts[target] == 0:
                self.scalers[target].fit(X)

            X_scaled = self.scalers[target].transform(X)
            self.models[target].partial_fit(X_scaled, [int(won)], classes=[0, 1])
            self._sample_counts[target] += 1

            if self._regime_sample_counts[reg][target] == 0:
                self._regime_scalers[reg][target].fit(X)

            X_reg_scaled = self._regime_scalers[reg][target].transform(X)
            self._regime_models[reg][target].partial_fit(X_reg_scaled, [int(won)], classes=[0, 1])
            self._regime_sample_counts[reg][target] += 1

            self._save_model(target)
        except Exception as e:
            logger.warning(f"LR fit error for target {target}: {e}")

    def _save_model(self, target: float) -> None:
        try:
            coef = self.models[target].coef_.tobytes() if hasattr(self.models[target].coef_, 'tobytes') else bytes()
            intercept = self.models[target].intercept_.tobytes() if hasattr(self.models[target].intercept_, 'tobytes') else bytes()
            scaler_mean = self.scalers[target].mean_.tobytes()
            scaler_scale = self.scalers[target].scale_.tobytes()
            sample_count = self._sample_counts[target]

            with self._save_lock:
                self._save_buffer[target] = (coef, intercept, scaler_mean, scaler_scale, sample_count)
                self._flush_counter += 1
                if self._flush_counter >= self._flush_threshold:
                    self._flush_buffer()
        except Exception as e:
            logger.warning(f"Could not serialize LR model for target {target}: {e}")

    def _flush_buffer(self):
        if not self._save_buffer:
            return
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                rows = [(t, *data) for t, data in self._save_buffer.items()]
                conn.executemany("""
                    INSERT INTO lr_models (target, coefficients, intercept, scaler_mean, scaler_scale, sample_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(target) DO UPDATE SET
                        coefficients=excluded.coefficients,
                        intercept=excluded.intercept,
                        scaler_mean=excluded.scaler_mean,
                        scaler_scale=excluded.scaler_scale,
                        sample_count=excluded.sample_count,
                        updated_at=CURRENT_TIMESTAMP
                """, rows)
                conn.commit()
            self._save_buffer.clear()
            self._flush_counter = 0
            logger.debug(f"Flushed {len(rows)} LR model writes to DB")
        except Exception as e:
            logger.warning(f"Could not flush LR models: {e}")

    def flush(self):
        with self._save_lock:
            self._flush_buffer()

    def record_round(
        self,
        target: float,
        won: bool,
        crash_history: List[float],
        tick_deltas: List[float],
        regime: str,
        regime_conf: float,
        qs_conf: float,
        qs_momentum: float,
        qs_coherence: float,
        consecutive_wins: int,
        consecutive_losses: int,
        balance_ratio: float,
    ) -> None:
        """Record round outcome and update LR model (both global and regime-specific)."""
        features = self._extract_features(
            crash_history, tick_deltas, regime, regime_conf,
            qs_conf, qs_momentum, qs_coherence,
            consecutive_wins, consecutive_losses, balance_ratio,
        )
        self.fit_target(target, features, won, regime)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                "INSERT INTO lr_training_log (target, won, features) VALUES (?, ?, ?)",
                (target, int(won), features.tobytes()),
            )
            conn.commit()

    def get_sample_count(self, target: float, regime: str = None) -> int:
        if regime and regime in REGIMES:
            return self._regime_sample_counts[regime].get(target, 0)
        return self._sample_counts.get(target, 0)

    def get_stats(self, regime: str = None) -> dict:
        if regime and regime in REGIMES:
            return {
                t: {
                    "samples": self._regime_sample_counts[regime].get(t, 0),
                    "ready": self._regime_sample_counts[regime].get(t, 0) >= self.min_samples,
                }
                for t in self.targets
            }
        return {
            t: {
                "samples": self._sample_counts[t],
                "ready": self._sample_counts[t] >= self.min_samples,
            }
            for t in self.targets
        }