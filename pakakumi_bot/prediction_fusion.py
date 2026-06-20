import os
import math
import numpy as np
from collections import deque
import config


class OracleSignal:
    def __init__(self, name: str, confidence: float, signal: str, value: float = 0.0):
        self.name = name
        self.confidence = max(0.0, min(1.0, confidence))
        self.signal = signal
        self.value = value

    def is_bet_signal(self) -> bool:
        return self.signal not in ("OBSERVE", "SKIP")

    def bet_weight(self) -> float:
        if self.signal == "BET":
            return 1.0
        return 0.0


class PredictionFusion:
    def __init__(self):
        self.oracles = []
        self.default_weights = {
            "tick_patterns": 0.15,
            "market_regime": 0.15,
            "streak_analysis": 0.10,
            "quantum_state": 0.15,
            "bayesian": 0.12,
            "distribution": 0.08,
            "high_multiplier": 0.15,
            "tail_risk": 0.10,
        }
        self._oracle_history = {name: deque(maxlen=50) for name in self.default_weights}
        self._decay_factor = 0.80

    def record_oracle_outcome(self, oracle_name: str, correct: bool):
        if oracle_name in self._oracle_history:
            self._oracle_history[oracle_name].append(1.0 if correct else 0.0)

    def get_dynamic_weight(self, oracle_name: str) -> float:
        history = self._oracle_history.get(oracle_name, [])
        if len(history) < 3:
            return self.default_weights.get(oracle_name, 0.1)
        weights = []
        decay = 1.0
        total_decay = 0.0
        for val in reversed(history):
            weights.append(val * decay)
            total_decay += decay
            decay *= self._decay_factor
        if total_decay == 0:
            return self.default_weights.get(oracle_name, 0.1)
        ewma = sum(weights) / total_decay
        base = self.default_weights.get(oracle_name, 0.1)
        adjusted = base * (0.5 + 0.5 * ewma)
        return max(0.01, adjusted)

    def get_dynamic_weights(self) -> dict:
        return {name: self.get_dynamic_weight(name) for name in self.default_weights}

    def save_state(self, db_path: str = "data/pakakumi_state.db") -> None:
        """Save prediction fusion oracle weights to database."""
        from persistence import safe_write
        import json
        history_serializable = {
            name: list(history) for name, history in self._oracle_history.items()
        }
        safe_write(
            db_path, "fusion_state",
            {
                "oracle_history": json.dumps(history_serializable),
                "decay_factor": self._decay_factor,
            }
        )

    def load_state(self, db_path: str = "data/pakakumi_state.db") -> bool:
        """Load prediction fusion oracle weights from database."""
        from persistence import safe_read
        import json
        result = safe_read(db_path, "fusion_state", ["oracle_history", "decay_factor"])
        if not result:
            return False
        try:
            history_data = json.loads(result["oracle_history"])
            self._oracle_history = {
                name: deque(history_data.get(name, []), maxlen=50)
                for name in self.default_weights
            }
            self._decay_factor = result["decay_factor"]
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not load fusion state: {e}")
            return False

    def register_oracle(self, name: str, signal: OracleSignal):
        self.oracles.append(signal)

    def clear(self):
        self.oracles.clear()

    def amplitude_fusion(self) -> dict:
        if not self.oracles:
            return {"confidence": 0.0, "signal": "OBSERVE",
                    "constructive": 0, "destructive": 0, "interference": 0}

        n = len(self.oracles)
        amplitudes = np.zeros(n, dtype=complex)
        dyn_weights = self.get_dynamic_weights()

        for i, o in enumerate(self.oracles):
            w = dyn_weights.get(o.name, 1.0 / n)
            weights_i = w
            phase = 0.0 if o.is_bet_signal() else math.pi
            magnitude = math.sqrt(max(0.001, o.confidence))
            amplitudes[i] = complex(
                magnitude * math.cos(phase),
                magnitude * math.sin(phase),
            )

        weights = np.array([dyn_weights.get(o.name, 1.0/n) for o in self.oracles])
        weights /= weights.sum()
        total = sum(weights[i] * amplitudes[i] for i in range(n))
        prob = abs(total) ** 2
        confidence = min(1.0, prob * n)

        constructive = 0
        destructive = 0
        for i in range(n):
            for j in range(i + 1, n):
                dot = (amplitudes[i] * np.conj(amplitudes[j])).real
                if dot > 0:
                    constructive += 1
                else:
                    destructive += 1

        bet_votes = sum(1 for o in self.oracles if o.is_bet_signal())
        threshold = n * 0.4

        if confidence >= 0.4 and bet_votes >= threshold:
            signal = "BET"
        elif constructive > destructive * 2:
            signal = "OBSERVE"
        else:
            signal = "SKIP"

        return {
            "confidence": round(float(confidence), 4),
            "signal": signal,
            "constructive": constructive,
            "destructive": destructive,
            "interference": round(float(prob), 4),
            "oracles": [
                {
                    "name": o.name,
                    "confidence": round(o.confidence, 3),
                    "signal": o.signal,
                }
                for o in self.oracles
            ],
        }

    def voting_fusion(self) -> dict:
        if not self.oracles:
            return {"confidence": 0.0, "signal": "OBSERVE"}

        dyn_weights = self.get_dynamic_weights()
        bet_votes = sum(1 for o in self.oracles if o.is_bet_signal())
        skip_votes = sum(1 for o in self.oracles if o.signal == "SKIP")

        weighted_bet = sum(
            dyn_weights.get(o.name, 0.1) * o.bet_weight()
            for o in self.oracles
        )
        total_weight = sum(dyn_weights.get(o.name, 0.1)
                          for o in self.oracles)
        norm_bet = weighted_bet / max(total_weight, 0.01)

        confidence = norm_bet
        if bet_votes > skip_votes and norm_bet >= 0.4:
            signal = "BET"
        elif norm_bet >= 0.3:
            signal = "OBSERVE"
        else:
            signal = "SKIP"

        return {
            "confidence": round(float(confidence), 4),
            "signal": signal,
            "bet_votes": bet_votes,
            "skip_votes": skip_votes,
            "weighted_bet": round(float(norm_bet), 3),
            "oracles": [
                {
                    "name": o.name,
                    "confidence": round(o.confidence, 3),
                    "signal": o.signal,
                }
                for o in self.oracles
            ],
        }


class TickPatternPredictor:
    def evaluate(self, highest_severity: int, cashout_count: int,
                 tick_deltas: list) -> OracleSignal:
        confidence = 0.0
        signal = "OBSERVE"
        if highest_severity >= 3:
            confidence = 0.95
            signal = "CASHOUT_NOW"
        elif highest_severity >= 2:
            confidence = 0.70
            signal = "CASHOUT_SOON"
        elif highest_severity >= 1:
            confidence = 0.40
        else:
            confidence = 0.0
        return OracleSignal("tick_patterns", confidence, signal)


class MarketRegimePredictor:
    def evaluate(self, regime: str, market_confidence: float, qstate=None) -> OracleSignal:
        if regime == "bullish" and market_confidence > 0.5:
            bullish_prob = 0.0
            if qstate is not None and hasattr(qstate, 'probabilities'):
                probs = qstate.probabilities()
                bullish_prob = probs.get("bullish", 0.0)
            if bullish_prob > 0.7:
                return OracleSignal("market_regime", 0.75, "BET", value=10.0)
            return OracleSignal("market_regime", 0.65, "BET")
        elif regime == "bearish" and market_confidence > 0.5:
            return OracleSignal("market_regime", 0.35, "SKIP")
        elif regime == "volatile":
            return OracleSignal("market_regime", 0.30, "SKIP")
        elif regime == "neutral" and market_confidence > 0.20:
            return OracleSignal("market_regime", 0.5, "BET")
        return OracleSignal("market_regime", 0.0, "OBSERVE")


class StreakPredictor:
    def evaluate(self, consecutive_losses: int, consecutive_wins: int,
                 history_len: int) -> OracleSignal:
        if consecutive_losses >= 4 and history_len >= 10:
            return OracleSignal("streak_analysis", 0.55, "BET")
        elif consecutive_losses >= 2:
            return OracleSignal("streak_analysis", 0.30, "SKIP")
        elif consecutive_wins >= 5:
            return OracleSignal("streak_analysis", 0.35, "OBSERVE")
        return OracleSignal("streak_analysis", 0.0, "OBSERVE")


class QuantumStatePredictor:
    def evaluate(self, qstate) -> OracleSignal:
        conf = qstate.confidence()
        bias = qstate.regime_bias()
        momentum = qstate.market_momentum()
        coherence = qstate.coherence()

        combined = conf * 0.4 + max(0, bias) * 0.3 + max(0, momentum) * 0.3
        if combined > 0.55 and coherence > 0.3:
            return OracleSignal("quantum_state", combined, "BET")
        elif combined < 0.3:
            return OracleSignal("quantum_state", 1.0 - combined, "SKIP")
        return OracleSignal("quantum_state", combined, "OBSERVE")


class BayesianPredictor:
    def evaluate(self, bayesian_p_win: float, target: float) -> OracleSignal:
        theoretical = 0.99 / target if target > 0 else 0.7
        edge = bayesian_p_win - theoretical
        if edge > 0.005:  # Relaxed from 0.03
            return OracleSignal("bayesian", 0.5 + edge * 5, "BET")
        elif edge < -0.03:
            return OracleSignal("bayesian", 0.5 - abs(edge) * 5, "SKIP")
        return OracleSignal("bayesian", 0.0, "OBSERVE")


class DistributionPredictor:
    def evaluate(self, chi2_report: dict, streak_report: dict) -> OracleSignal:
        if not chi2_report or not streak_report:
            return OracleSignal("distribution", 0.0, "OBSERVE")
        if chi2_report.get("reject"):
            return OracleSignal("distribution", 0.20, "SKIP")
        if streak_report.get("anomalous"):
            return OracleSignal("distribution", 0.85, "BET")
        return OracleSignal("distribution", 0.0, "OBSERVE")


class HighMultiplierPredictor:
    def evaluate(self, high_mult_stats: dict, qstate) -> OracleSignal:
        if not high_mult_stats:
            return OracleSignal("high_multiplier", 0.0, "OBSERVE")

        freq = high_mult_stats.get("high_crash_frequency", 0.0)
        is_bullish_extreme = high_mult_stats.get("is_bullish_extreme", False)
        qstate_prob = qstate.probabilities() if qstate else {}
        bullish_prob = qstate_prob.get("bullish", 0.25) if qstate_prob else 0.25
        coherence = qstate.coherence() if qstate else 0.0

        if is_bullish_extreme and bullish_prob > 0.5 and freq > 0.20:
            return OracleSignal("high_multiplier", 0.75, "BET")
        elif is_bullish_extreme and bullish_prob > 0.4:
            return OracleSignal("high_multiplier", 0.55, "BET")
        elif freq > 0.30:
            return OracleSignal("high_multiplier", 0.60, "OBSERVE")
        elif coherence > 0.6 and bullish_prob > 0.4:
            return OracleSignal("high_multiplier", 0.45, "OBSERVE")
        return OracleSignal("high_multiplier", 0.30, "SKIP")


class TailRiskPredictor:
    def evaluate(self, chi2_report: dict, ev_analysis: dict) -> OracleSignal:
        if not ev_analysis:
            return OracleSignal("tail_risk", 0.0, "OBSERVE")

        if chi2_report and chi2_report.get("reject"):
            return OracleSignal("tail_risk", 0.25, "SKIP")

        shape = ev_analysis.get("shape_parameter", 0.0)
        prob_exceed = ev_analysis.get("prob_exceed_10x", 0.0)
        return_level = ev_analysis.get("return_level_100", 0.0)

        if shape > 0.1 and prob_exceed > 0.15:
            return OracleSignal("tail_risk", 0.70, "BET")
        elif shape > 0 and prob_exceed > 0.10:
            return OracleSignal("tail_risk", 0.55, "OBSERVE")
        elif return_level > 15.0:
            return OracleSignal("tail_risk", 0.0, "OBSERVE")
        return OracleSignal("tail_risk", 0.40, "SKIP")
