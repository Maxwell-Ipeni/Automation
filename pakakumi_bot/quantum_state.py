import os
import sqlite3
import math
import random
import statistics
import json

import numpy as np

try:
    import cmath
except ImportError:
    import math as cmath


class QuantumMarketState:
    N_BASIS = 4
    BASIS_LABELS = ["bearish", "bullish", "neutral", "volatile"]

    def __init__(self):
        self.amplitudes = np.array(
            [complex(0.5, 0.0) for _ in range(self.N_BASIS)], dtype=complex
        )
        self._normalize()
        self.entropy_history = []
        self.coherence_history = []

    def _normalize(self):
        norm = math.sqrt(sum(abs(a) ** 2 for a in self.amplitudes))
        if norm > 1e-12:
            self.amplitudes /= norm

    def observe(self) -> str:
        probs = [abs(a) ** 2 for a in self.amplitudes]
        return random.choices(self.BASIS_LABELS, weights=probs, k=1)[0]

    def probabilities(self) -> dict:
        total = sum(abs(a) ** 2 for a in self.amplitudes)
        return {
            label: abs(a) ** 2 / total if total > 0 else 0.25
            for label, a in zip(self.BASIS_LABELS, self.amplitudes)
        }

    def update(self, crash_value: float, recent_crashes: list = None):
        theta = math.atan(crash_value / 5.0)

        delta_p = 0.0
        if recent_crashes and len(recent_crashes) >= 3:
            recent_3 = recent_crashes[-3:]
            delta_p = statistics.stdev(recent_3) if len(recent_3) > 1 else 0

        U = np.zeros((self.N_BASIS, self.N_BASIS), dtype=complex)

        U[0, 0] = cmath.exp(1j * theta * 0.5)
        U[1, 1] = cmath.exp(-1j * theta * 0.3)
        U[2, 2] = complex(1.0, 0.0)
        U[3, 3] = cmath.exp(1j * theta * 0.1 * (1.0 + delta_p))

        for i in range(self.N_BASIS):
            for j in range(self.N_BASIS):
                if i != j:
                    coupling = 0.05 * math.sin(theta) * math.exp(-abs(i - j))
                    U[i, j] = complex(coupling, 0.0)

        self.amplitudes = U @ self.amplitudes
        self._normalize()

        ent = self.von_neumann_entropy()
        self.entropy_history.append(ent)
        if len(self.entropy_history) > 100:
            self.entropy_history.pop(0)

        coh = self.coherence()
        self.coherence_history.append(coh)
        if len(self.coherence_history) > 100:
            self.coherence_history.pop(0)

    def von_neumann_entropy(self) -> float:
        probs = [abs(a) ** 2 for a in self.amplitudes]
        total = sum(probs)
        if total < 1e-12:
            return 0.0
        probs = [p / total for p in probs]
        S = 0.0
        for p in probs:
            if p > 1e-12:
                S -= p * math.log2(p)
        return S / math.log2(self.N_BASIS)

    def coherence(self) -> float:
        rho = np.outer(self.amplitudes, np.conj(self.amplitudes))
        diag_rho = np.diag(np.diag(rho))
        diff = rho - diag_rho
        return float(np.sum(np.abs(diff))) / self.N_BASIS

    def confidence(self) -> float:
        ent = self.von_neumann_entropy()
        confidence = 1.0 - ent
        coh = self.coherence()
        confidence = (confidence + coh) / 2.0
        return max(0.0, min(1.0, confidence))

    def market_momentum(self) -> float:
        if len(self.entropy_history) < 3:
            return 0.0
        recent = self.entropy_history[-3:]
        if recent[-1] < recent[0] * 0.9:
            return 0.3
        elif recent[-1] > recent[0] * 1.1:
            return -0.2
        return 0.0

    def regime_bias(self) -> float:
        probs = self.probabilities()
        bear = probs.get("bearish", 0.25)
        bull = probs.get("bullish", 0.25)
        return bull - bear

    def amplitude_vector(self) -> np.ndarray:
        return self.amplitudes.copy()

    def state_dict(self) -> dict:
        return {
            "amplitudes": [complex(round(a.real, 4), round(a.imag, 4))
                          for a in self.amplitudes],
            "probabilities": self.probabilities(),
            "entropy": round(float(self.von_neumann_entropy()), 4),
            "coherence": round(float(self.coherence()), 4),
            "confidence": round(float(self.confidence()), 4),
            "momentum": round(float(self.market_momentum()), 4),
            "regime_bias": round(float(self.regime_bias()), 4),
            "observed_regime": self.observe(),
        }

    def save_state(self, db_path: str = "data/pakakumi_state.db") -> None:
        """Save quantum state to database for persistence across sessions."""
        from persistence import safe_write
        amplitudes_json = json.dumps([
            {"real": float(a.real), "imag": float(a.imag)}
            for a in self.amplitudes
        ])
        entropy_json = json.dumps([float(x) for x in self.entropy_history])
        coherence_json = json.dumps([float(x) for x in self.coherence_history])
        safe_write(
            db_path, "quantum_state",
            {
                "amplitudes": amplitudes_json,
                "entropy_history": entropy_json,
                "coherence_history": coherence_json,
            }
        )

    def load_state(self, db_path: str = "data/pakakumi_state.db") -> bool:
        """Load quantum state from database. Returns True if state was loaded."""
        from persistence import safe_read
        result = safe_read(db_path, "quantum_state",
                          ["amplitudes", "entropy_history", "coherence_history"])
        if not result:
            return False
        try:
            amplitudes_data = json.loads(result["amplitudes"])
            self.amplitudes = np.array([
                complex(d["real"], d["imag"]) for d in amplitudes_data
            ], dtype=complex)
            self.entropy_history = json.loads(result["entropy_history"])
            self.coherence_history = json.loads(result["coherence_history"])
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not load quantum state: {e}")
            return False


class AmplitudeEstimation:
    def __init__(self, n_oracles: int = 6):
        self.n_oracles = n_oracles
        self.amplitudes = np.array(
            [complex(1.0 / math.sqrt(n_oracles), 0.0) for _ in range(n_oracles)],
            dtype=complex,
        )
        self.weights = np.ones(n_oracles) / n_oracles

    def set_oracle(self, index: int, confidence: float, signal_value: float):
        phase = 0.0 if signal_value >= 0 else math.pi
        magnitude = math.sqrt(max(0.0, min(1.0, confidence)))
        self.amplitudes[index] = complex(
            magnitude * math.cos(phase),
            magnitude * math.sin(phase),
        )

    def estimate(self) -> float:
        total = sum(
            self.weights[i] * self.amplitudes[i]
            for i in range(self.n_oracles)
        )
        prob = abs(total) ** 2
        return min(1.0, prob * self.n_oracles)

    def interference_pattern(self) -> list:
        pairs = []
        for i in range(self.n_oracles):
            for j in range(i + 1, self.n_oracles):
                dot = (self.amplitudes[i] * np.conj(self.amplitudes[j])).real
                pairs.append({
                    "pair": (i, j),
                    "interference": round(float(dot), 4),
                    "constructive": dot > 0,
                })
        return pairs
