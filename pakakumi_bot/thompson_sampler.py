"""
Thompson Sampling for dynamic cashout target selection.
Bayesian multi-armed bandit with sliding window for non-stationarity.
"""
import numpy as np
import json
import sqlite3
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ThompsonTargetSampler:
    """
    Thompson Sampling for cashout target selection.
    
    Each target is an arm with Beta(alpha, beta) posterior.
    Sliding window decay handles non-stationary environments.
    """
    
    def __init__(
        self,
        targets: List[float],
        db_path: str = "data/thompson.db",
        window: int = 200,
        decay_factor: float = 0.95
    ):
        self.targets = sorted(targets)
        self.window = window
        self.decay_factor = decay_factor
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # In-memory posteriors: Beta(alpha, beta) per target
        self.alpha = {t: 1.0 for t in self.targets}
        self.beta = {t: 1.0 for t in self.targets}
        self.total_counts = {t: 0 for t in self.targets}
        
        self._init_db()
        self._load_from_db()
    
    def _init_db(self):
        """Initialize SQLite database for persistence."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS thompson_posteriors (
                    target REAL PRIMARY KEY,
                    alpha REAL NOT NULL,
                    beta REAL NOT NULL,
                    wins INTEGER NOT NULL,
                    losses INTEGER NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS thompson_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target REAL NOT NULL,
                    won INTEGER NOT NULL,
                    alpha_before REAL,
                    beta_before REAL,
                    alpha_after REAL,
                    beta_after REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
    
    def _load_from_db(self):
        """Load posteriors from database on startup."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            cursor = conn.execute(
                "SELECT target, alpha, beta, wins, losses FROM thompson_posteriors"
            )
            for row in cursor.fetchall():
                target, alpha, beta, wins, losses = row
                if target in self.alpha:
                    self.alpha[target] = alpha
                    self.beta[target] = beta
                    self.total_counts[target] = wins + losses
        logger.info(f"Loaded Thompson posteriors for {len(self.alpha)} targets")
    
    def _save_to_db(self, target: float, won: bool):
        """Persist updated posterior to database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            wins = int(self.alpha[target] - 1)
            losses = int(self.beta[target] - 1)
            if won:
                wins += 1
            else:
                losses += 1
            
            conn.execute("""
                INSERT INTO thompson_posteriors (target, alpha, beta, wins, losses)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(target) DO UPDATE SET
                    alpha=excluded.alpha,
                    beta=excluded.beta,
                    wins=excluded.wins,
                    losses=excluded.losses,
                    updated_at=CURRENT_TIMESTAMP
            """, (target, self.alpha[target], self.beta[target], wins, losses))
            
            conn.execute("""
                INSERT INTO thompson_history 
                (target, won, alpha_before, beta_before, alpha_after, beta_after)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (target, int(won), 
                  self.alpha[target] - (1 if won else 0),
                  self.beta[target] - (0 if won else 1),
                  self.alpha[target], self.beta[target]))
            conn.commit()
    
    def sample(self, context: Optional[dict] = None) -> float:
        """
        Thompson Sampling: draw from Beta(alpha, beta) for each arm,
        return target with highest sample.
        """
        samples = {}
        for t in self.targets:
            # Sample from Beta(alpha, beta)
            sample = np.random.beta(self.alpha[t], self.beta[t])
            samples[t] = sample
        
        best_target = max(self.targets, key=lambda t: samples[t] * t)
        logger.debug(f"Thompson samples: { {k: f'{v:.4f}' for k, v in samples.items()} } -> {best_target}x")
        return best_target
    
    def update(self, target: float, won: bool):
        """Update posterior after observing round outcome."""
        # Round to 2 decimal places to handle float precision issues
        target_rounded = round(target, 2)
        # Find closest target in grid if exact match not found
        if target_rounded not in self.alpha:
            closest = min(self.targets, key=lambda t: abs(t - target_rounded))
            if abs(closest - target_rounded) > 0.05:
                logger.warning(f"Target {target} (rounded {target_rounded}) not close to any grid target, skipping")
                return
            target_rounded = closest
            logger.debug(f"Using closest target {target_rounded} for {target}")
        
        # Bayesian update: Beta(alpha, beta) -> Beta(alpha+win, beta+loss)
        if won:
            self.alpha[target_rounded] += 1.0
        else:
            self.beta[target_rounded] += 1.0

        # Sliding window decay for non-stationarity
        total = sum(self.alpha.values()) + sum(self.beta.values()) - 2 * len(self.targets)
        if total > self.window:
            for t in self.targets:
                self.alpha[t] = 1.0 + (self.alpha[t] - 1.0) * 0.95
                self.beta[t] = 1.0 + (self.beta[t] - 1.0) * 0.95

        self._save_to_db(target_rounded, won)
        logger.debug(f"Updated {target_rounded}x: won={won}, alpha={self.alpha[target_rounded]:.2f}, beta={self.beta[target_rounded]:.2f}")
    
    def get_posteriors(self) -> Dict[float, dict]:
        """Return current posterior stats for monitoring."""
        return {
            t: {
                "alpha": self.alpha[t],
                "beta": self.beta[t],
                "mean": self.alpha[t] / (self.alpha[t] + self.beta[t]),
                "variance": (self.alpha[t] * self.beta[t]) / 
                           ((self.alpha[t] + self.beta[t])**2 * (self.alpha[t] + self.beta[t] + 1)),
                "samples": int(self.alpha[t] + self.beta[t] - 2)
            }
            for t in self.targets
        }
    
    def get_best_empirical(self) -> float:
        """Return target with highest empirical win rate (for comparison)."""
        best = None
        best_rate = -1
        for t in self.targets:
            total = self.alpha[t] + self.beta[t] - 2  # subtract prior
            if total > 5:  # minimum samples
                rate = (self.alpha[t] - 1) / total
                if rate > best_rate:
                    best_rate = rate
                    best = t
        return best or self.targets[len(self.targets)//2]

    def predict_crash_range(self, n_samples: int = 1000) -> dict:
        """
        Predict crash point distribution by sampling from posteriors.
        Returns dict of {target: probability_of_exceeding}
        """
        samples_per_target = {}
        for t in self.targets:
            total = self.alpha[t] + self.beta[t] - 2
            if total < 3:
                samples_per_target[t] = 0.0
                continue
            p_win = (self.alpha[t] - 1) / total
            samples_per_target[t] = p_win

        result = {
            t: {
                "prob_exceed": round(samples_per_target.get(t, 0.0), 4),
                "expected_value": round(t * samples_per_target.get(t, 0.0), 2),
            }
            for t in self.targets
        }
        return result

    def get_crash_point_estimate(self, percentile: float = 0.5) -> float:
        """
        Get crash point estimate at given percentile.
        0.5 = median, 0.9 = 90th percentile (aggressive)
        """
        samples = []
        for t in self.targets:
            total = self.alpha[t] + self.beta[t] - 2
            if total < 3:
                continue
            n_draws = max(10, int(total * 0.1))
            for _ in range(n_draws):
                sampled_prob = np.random.beta(self.alpha[t], self.beta[t])
                samples.append(sampled_prob * t)

        if not samples:
            return self.targets[len(self.targets) // 2]
        return float(np.percentile(samples, percentile * 100))

    def sample_with_context(self, context: dict) -> float:
        """
        Context-aware Thompson sampling.
        Adjusts priors based on regime, momentum, streaks.
        """
        adjusted_alpha = {t: self.alpha[t] for t in self.targets}
        adjusted_beta = {t: self.beta[t] for t in self.targets}

        regime = context.get("regime", "neutral")
        momentum = context.get("momentum", 0.0)
        consecutive_wins = context.get("consecutive_wins", 0)
        consecutive_losses = context.get("consecutive_losses", 0)
        high_mult_stats = context.get("high_mult_stats", {})

        if regime == "bullish":
            for t in self.targets:
                if t >= 5.0:
                    adjusted_alpha[t] *= 1.2
                elif t <= 2.0:
                    adjusted_beta[t] *= 1.1

        if momentum > 0.2:
            for t in self.targets:
                if t >= 10.0:
                    adjusted_alpha[t] *= 1.3
                elif t >= 5.0:
                    adjusted_alpha[t] *= 1.15

        if consecutive_wins >= 3:
            for t in self.targets:
                if t >= 10.0:
                    adjusted_alpha[t] *= 1.3
                elif t >= 5.0:
                    adjusted_alpha[t] *= 1.2

        if consecutive_losses >= 2:
            for t in self.targets:
                if t >= 3.0:
                    adjusted_beta[t] *= 1.5
                elif t >= 2.0:
                    adjusted_beta[t] *= 1.2

        is_bullish_extreme = high_mult_stats.get("is_bullish_extreme", False)
        if is_bullish_extreme:
            for t in self.targets:
                if t >= 10.0:
                    adjusted_alpha[t] *= 1.4
                elif t >= 5.0:
                    adjusted_alpha[t] *= 1.25

        samples = {t: np.random.beta(adjusted_alpha[t], adjusted_beta[t]) for t in self.targets}
        best_target = max(self.targets, key=lambda t: samples[t] * t)
        return best_target


# Target grid - denser near 1.0 where Kelly is viable, extended for high multipliers
TARGET_GRID = [
    1.05, 1.06, 1.07, 1.08, 1.09, 1.10,
    1.12, 1.15, 1.18, 1.20, 1.25, 1.30, 1.35,
    1.42, 1.50, 1.60, 1.75, 1.80, 1.90, 2.00,
    2.25, 2.50, 2.75, 3.00,
    5.00, 7.00, 10.00, 15.00, 20.00, 30.00, 50.00
]

HIGH_MULTIPLIER_TARGETS = [5.00, 7.00, 10.00, 15.00, 20.00, 30.00, 50.00]

# Training targets — subset of TARGET_GRID for model training metrics.
# These cover low, mid, and high range. Add/remove as needed but keep
# 1.20, 1.42, 1.80 for DB schema backward compatibility.
TRAINING_TARGETS = [1.10, 1.20, 1.35, 1.42, 1.50, 1.80, 2.00, 2.50, 3.00]