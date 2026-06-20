"""
Quantitative crash-point prediction via feature engineering + online learning.
Uses log(crash) as the target to handle the wide dynamic range (1.01x to 100x+).
"""
import math
import random
from collections import deque
from typing import List, Tuple
import numpy as np


class OnlineCrashPredictor:
    """
    Online learning predictor for crash games.
    Stores log(crash) values to handle scale; predicts log(crash) via linear model.
    """

    def __init__(self, window: int = 50, learning_rate: float = 0.005):
        self.window = window
        self.lr = learning_rate
        self.history: deque = deque(maxlen=window * 2)  # raw crashes
        self.log_history: deque = deque(maxlen=window * 2)  # log(crash)
        self.n_features = 14  # see _extract_features()

        # Online linear model: log_crash = w · x + b
        scale = 0.01
        self.w = np.random.randn(self.n_features) * scale
        self.b = 0.5  # log(1.65) ≈ 0.5 as reasonable prior
        self.w_ema = self.w.copy()
        self.b_ema = self.b
        self.ema_decay = 0.95

        # Running stats for z-score normalization
        self.sum_x = np.zeros(self.n_features)
        self.sum_sq = np.zeros(self.n_features)
        self.count = 0

        self.errors = deque(maxlen=100)
        self._last_x_norm = None

    # ------------------------------------------------------------------
    # feature engineering — all features are derived from log(crash) values
    # ------------------------------------------------------------------
    def _extract_features(self) -> np.ndarray:
        """Return feature vector from log(crash) history."""
        h = list(self.log_history)
        n = len(h)
        if n < 5:
            return np.zeros(self.n_features)

        last5 = h[-5:]
        last10 = h[-10:] if n >= 10 else h
        last20 = h[-20:] if n >= 20 else h

        # Means
        m5 = sum(last5) / len(last5)
        m10 = sum(last10) / len(last10)
        m20 = sum(last20) / len(last20)

        # Std devs
        def _std(data):
            if len(data) < 2:
                return 0.0
            mu = sum(data) / len(data)
            return math.sqrt(sum((x - mu) ** 2 for x in data) / len(data))

        v5 = _std(last5)
        v10 = _std(last10)
        v20 = _std(last20)

        # Momentum
        mom_5_10 = (m5 - m10) / max(v10, 1e-6)
        mom_5_20 = (m5 - m20) / max(v20, 1e-6)

        # Last few log-crashes (normalized scale)
        latest = h[-1]
        second = h[-2]
        third = h[-3]
        fourth = h[-4]
        fifth = h[-5]

        # Min/max in window (proxy for regime)
        min10 = min(last10)
        max10 = max(last10)

        feat = np.array([
            latest,            # f0
            second,            # f1
            third,             # f2
            fourth,            # f3
            fifth,             # f4
            m5,                # f5
            m10,               # f6
            m20,               # f7
            v5,                # f8
            v10,               # f9
            v20,               # f10
            mom_5_10,          # f11
            mom_5_20,          # f12
            max10 - min10,     # f13: range (regime width)
        ], dtype=float)
        return feat

    def _update_stats(self, x: np.ndarray):
        self.sum_x += x
        self.sum_sq += x ** 2
        self.count += 1

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.count < 5:
            return x
        mean = self.sum_x / self.count
        var = self.sum_sq / self.count - mean ** 2
        std = np.sqrt(var + 1e-8)
        return (x - mean) / std

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def add_crash(self, crash: float):
        """Feed a new observed crash."""
        self.history.append(crash)
        lc = math.log(crash) if crash > 0 else 0.0
        self.log_history.append(lc)
        if len(self.log_history) >= 5:
            x = self._extract_features()
            self._update_stats(x)

    def predict(self) -> Tuple[float, float]:
        """Predict next crash point. Returns (crash, confidence)."""
        x = self._extract_features()
        x_norm = self._normalize(x)
        self._last_x_norm = x_norm

        w = self.w_ema
        b = self.b_ema
        log_pred = float(np.dot(w, x_norm) + b)

        # Convert back from log-space
        crash_pred = math.exp(log_pred)

        # Bound: crash games are [1.01, 200]
        crash_pred = max(1.01, min(100.0, crash_pred))

        if self.errors:
            mae = sum(self.errors) / len(self.errors)
            confidence = max(0.05, min(0.85, 2.0 / (2.0 + mae)))
        else:
            confidence = 0.1

        return crash_pred, confidence

    def update(self, actual_crash: float):
        """SGD update: predict then adjust weights toward actual."""
        if self._last_x_norm is None:
            return

        x_norm = self._last_x_norm
        w = self.w_ema
        b = self.b_ema

        log_actual = math.log(actual_crash) if actual_crash > 0 else 0.0
        log_pred = float(np.dot(w, x_norm) + b)

        error = log_pred - log_actual  # error in log-space
        self.errors.append(abs(error))

        # SGD gradient for log-space MSE
        lr = self.lr / (1.0 + 0.0005 * self.count)
        grad_w = 2.0 * error * x_norm
        grad_b = 2.0 * error

        self.w -= lr * grad_w
        self.b -= lr * grad_b

        # EMA smoothing
        self.w_ema = self.ema_decay * self.w_ema + (1 - self.ema_decay) * self.w
        self.b_ema = self.ema_decay * self.b_ema + (1 - self.ema_decay) * self.b

    def get_weights(self) -> dict:
        return {
            "w_ema": self.w_ema.tolist(),
            "b_ema": float(self.b_ema),
            "n_samples": self.count,
            "mae": sum(self.errors) / len(self.errors) if self.errors else None,
            "ema_decay": self.ema_decay,
        }