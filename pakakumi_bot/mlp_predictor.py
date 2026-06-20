"""
Single MLP replacing 155 LRs + 8 oracles + amplitude fusion.
Architecture: 23 -> 64 -> 64 -> 31 with ReLU hidden, sigmoid output.
Trained via experience replay with minibatch SGD.
"""

import random
import numpy as np
from collections import deque
from typing import Dict, List, Optional

from thompson_sampler import TARGET_GRID


REGIMES = ["bullish", "bearish", "neutral", "volatile"]


def extract_features(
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
    """Build 23-dim feature vector (matches online_lr._extract_features)."""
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

    return np.array(feats, dtype=np.float64)


class CrashMLP:
    """3-layer MLP for crash win probability prediction."""

    def __init__(self, n_features: int = 23, n_hidden: int = 64, n_targets: int = 31, lr: float = 0.01):
        scale1 = np.sqrt(2.0 / n_features)
        self.W1 = np.random.randn(n_features, n_hidden).astype(np.float64) * scale1
        self.b1 = np.zeros(n_hidden, dtype=np.float64)
        scale2 = np.sqrt(2.0 / n_hidden)
        self.W2 = np.random.randn(n_hidden, n_hidden).astype(np.float64) * scale2
        self.b2 = np.zeros(n_hidden, dtype=np.float64)
        scale3 = np.sqrt(2.0 / n_hidden)
        self.W3 = np.random.randn(n_hidden, n_targets).astype(np.float64) * scale3
        self.b3 = np.zeros(n_targets, dtype=np.float64)
        self.lr = lr

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(0, self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        self.out = 1.0 / (1.0 + np.exp(-np.clip(self.z3, -20, 20)))
        return self.out

    def backward(self, X: np.ndarray, y: np.ndarray):
        batch = X.shape[0]
        d_z3 = (self.out - y) / batch
        d_W3 = self.a2.T @ d_z3
        d_b3 = d_z3.sum(axis=0)
        d_a2 = d_z3 @ self.W3.T
        d_z2 = d_a2 * (self.z2 > 0)
        d_W2 = self.a1.T @ d_z2
        d_b2 = d_z2.sum(axis=0)
        d_a1 = d_z2 @ self.W2.T
        d_z1 = d_a1 * (self.z1 > 0)
        d_W1 = X.T @ d_z1
        d_b1 = d_z1.sum(axis=0)
        self.W1 -= self.lr * d_W1
        self.b1 -= self.lr * d_b1
        self.W2 -= self.lr * d_W2
        self.b2 -= self.lr * d_b2
        self.W3 -= self.lr * d_W3
        self.b3 -= self.lr * d_b3


class MLPPredictor:
    """Online MLP predictor with experience replay.

    Replaces online_lr.evaluate() + prediction_fusion.run_fusion().
    Outputs p_win for all 31 targets in TARGET_GRID from a single forward pass.
    Every round outcome labels ALL targets (crash_point >= t -> won).
    """

    def __init__(
        self,
        targets: List[float] = None,
        buffer_size: int = 2000,
        min_samples: int = 50,
        n_features: int = 23,
    ):
        self.targets = targets or TARGET_GRID
        self.n_targets = len(self.targets)
        self.model = CrashMLP(n_features=n_features, n_targets=self.n_targets)
        self.buffer: deque = deque(maxlen=buffer_size)
        self.rounds_seen = 0
        self._predict_counter = 0
        self.min_samples = min_samples
        self.n_features = n_features
        self._train_counter = 0

    def predict(self, features: np.ndarray):
        if self.rounds_seen < self.min_samples:
            return None
        self._predict_counter += 1
        X = features.reshape(1, -1).astype(np.float64)
        p_win = self.model.forward(X)[0]
        edges = {}
        for i, t in enumerate(self.targets):
            theoretical = 0.99 / t
            edges[t] = float(p_win[i]) - theoretical
        # Log MLP outputs every 10th call to verify diverse predictions
        if self._predict_counter % 10 == 0:
            sorted_p = sorted([(t, float(p_win[i])) for i, t in enumerate(self.targets)], key=lambda x: x[1], reverse=True)
            sorted_e = sorted(edges.items(), key=lambda x: x[1], reverse=True)
            print(f"[MLP_OUT] round={self.rounds_seen} top3_p={sorted_p[:3]} top3_e={sorted_e[:3]}")
        return {t: float(p_win[i]) for i, t in enumerate(self.targets)}, edges

    @property
    def ready(self) -> bool:
        return self.rounds_seen >= self.min_samples

    def record_round(self, features: np.ndarray, crash_point: float):
        won = np.zeros(self.n_targets, dtype=np.float64)
        for i, t in enumerate(self.targets):
            won[i] = 1.0 if crash_point >= t else 0.0
        self.buffer.append((features.copy(), won))
        self.rounds_seen += 1
        if self.rounds_seen >= self.min_samples:
            self._train_counter += 1
            if self._train_counter % 5 == 0:
                self._train_step()

    def _train_step(self, batch_size: int = 64, epochs: int = 5):
        n = min(batch_size, len(self.buffer))
        batch = random.sample(self.buffer, n)
        X = np.array([b[0] for b in batch], dtype=np.float64)
        y = np.array([b[1] for b in batch], dtype=np.float64)
        for _ in range(epochs):
            self.model.forward(X)
            self.model.backward(X, y)

    def get_state(self) -> dict:
        return {
            "rounds_seen": self.rounds_seen,
            "ready": self.rounds_seen >= self.min_samples,
            "buffer_size": len(self.buffer),
        }
