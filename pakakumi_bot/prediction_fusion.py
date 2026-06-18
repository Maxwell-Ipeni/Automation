import math
import numpy as np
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
            "tick_patterns": 0.20,
            "market_regime": 0.20,
            "streak_analysis": 0.15,
            "quantum_state": 0.20,
            "bayesian": 0.15,
            "distribution": 0.10,
        }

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
        weights = np.ones(n) / n

        for i, o in enumerate(self.oracles):
            w = self.default_weights.get(o.name, 1.0 / n)
            weights[i] = w
            phase = 0.0 if o.is_bet_signal() else math.pi
            magnitude = math.sqrt(max(0.001, o.confidence))
            amplitudes[i] = complex(
                magnitude * math.cos(phase),
                magnitude * math.sin(phase),
            )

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

        bet_votes = sum(1 for o in self.oracles if o.is_bet_signal())
        skip_votes = sum(1 for o in self.oracles if o.signal == "SKIP")

        weighted_bet = sum(
            self.default_weights.get(o.name, 0.1) * o.bet_weight()
            for o in self.oracles
        )
        total_weight = sum(self.default_weights.get(o.name, 0.1)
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
            confidence = 0.50
        return OracleSignal("tick_patterns", confidence, signal)


class MarketRegimePredictor:
    def evaluate(self, regime: str, market_confidence: float) -> OracleSignal:
        if regime == "bullish" and market_confidence > 0.5:
            return OracleSignal("market_regime", 0.65, "BET")
        elif regime == "bearish" and market_confidence > 0.5:
            return OracleSignal("market_regime", 0.35, "SKIP")
        elif regime == "volatile":
            return OracleSignal("market_regime", 0.30, "SKIP")
        return OracleSignal("market_regime", 0.50, "OBSERVE")


class StreakPredictor:
    def evaluate(self, consecutive_losses: int, consecutive_wins: int,
                 history_len: int) -> OracleSignal:
        if consecutive_losses >= 4 and history_len >= 10:
            return OracleSignal("streak_analysis", 0.55, "BET")
        elif consecutive_losses >= 2:
            return OracleSignal("streak_analysis", 0.30, "SKIP")
        elif consecutive_wins >= 5:
            return OracleSignal("streak_analysis", 0.35, "OBSERVE")
        return OracleSignal("streak_analysis", 0.50, "OBSERVE")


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
        if edge > 0.03:
            return OracleSignal("bayesian", 0.5 + edge * 5, "BET")
        elif edge < -0.03:
            return OracleSignal("bayesian", 0.5 - abs(edge) * 5, "SKIP")
        return OracleSignal("bayesian", 0.50, "OBSERVE")


class DistributionPredictor:
    def evaluate(self, chi2_report: dict, streak_report: dict) -> OracleSignal:
        if not chi2_report or not streak_report:
            return OracleSignal("distribution", 0.50, "OBSERVE")
        if chi2_report.get("reject"):
            return OracleSignal("distribution", 0.20, "SKIP")
        if streak_report.get("anomalous"):
            return OracleSignal("distribution", 0.85, "BET")
        return OracleSignal("distribution", 0.50, "OBSERVE")
