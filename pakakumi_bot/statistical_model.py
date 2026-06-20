import numpy as np
from collections import deque
import logging
import config
import hash_utils
from thompson_sampler import TRAINING_TARGETS

logger = logging.getLogger(__name__)


class StatisticalModel:
    """Statistical crash prediction without ML libraries"""

    def __init__(self, history_size: int = 100):
        self.history_size = history_size
        self.crash_history = deque(maxlen=history_size)
        self.regime = "neutral"
        self.regime_confidence = 0.5
        self.last_analysis = {}

    def add_crash(self, crash: float):
        self.crash_history.append(crash)

    def get_features(self) -> dict:
        """Extract features from crash history"""
        if len(self.crash_history) < 10:
            return {}

        data = list(self.crash_history)
        features = {}

        features['crash_mean_5'] = np.mean(data[-5:])
        features['crash_mean_20'] = np.mean(data[-20:]) if len(data) >= 20 else np.mean(data)
        features['crash_std_5'] = np.std(data[-5:]) if len(data) >= 5 else 0
        features['crash_std_20'] = np.std(data[-20:]) if len(data) >= 20 else np.std(data)

        features['crash_min_20'] = np.min(data[-20:]) if len(data) >= 20 else np.min(data)
        features['crash_max_20'] = np.max(data[-20:]) if len(data) >= 20 else np.max(data)

        features['lag_1'] = data[-1] if len(data) >= 1 else 0
        features['lag_2'] = data[-2] if len(data) >= 2 else 0
        features['lag_3'] = data[-3] if len(data) >= 3 else 0
        features['lag_5'] = data[-5] if len(data) >= 5 else 0
        features['lag_10'] = data[-10] if len(data) >= 10 else 0

        low_5 = sum(1 for c in data[-5:] if c < 1.5)
        high_5 = sum(1 for c in data[-5:] if c >= 3.0)
        features['low_crash_count_5'] = low_5
        features['high_crash_count_5'] = high_5

        low_20 = sum(1 for c in data[-20:] if c < 1.5)
        high_20 = sum(1 for c in data[-20:] if c >= 5.0)
        features['low_crash_count_20'] = low_20
        features['high_crash_count_20'] = high_20

        features['pct_below_1_5_20'] = low_20 / min(len(data), 20)
        features['pct_above_5_0_20'] = high_20 / min(len(data), 20)

        streak = 0
        for c in reversed(data):
            if c < 1.5:
                streak += 1
            else:
                break
        features['current_loss_streak'] = streak

        streak = 0
        for c in reversed(data):
            if c >= 2.0:
                streak += 1
            else:
                break
        features['current_win_streak'] = streak

        features['regime_confidence'] = self.regime_confidence
        features['regime_bearish'] = 1.0 if self.regime == "bearish" else 0.0
        features['regime_bullish'] = 1.0 if self.regime == "bullish" else 0.0
        features['regime_neutral'] = 1.0 if self.regime == "neutral" else 0.0
        features['regime_volatile'] = 1.0 if self.regime == "volatile" else 0.0

        return features

    def detect_regime(self) -> str:
        """Detect current market regime"""
        if len(self.crash_history) < 20:
            return "neutral"

        data = list(self.crash_history)
        recent = data[-20:]

        low_ratio = sum(1 for c in recent if c < 1.5) / len(recent)
        high_ratio = sum(1 for c in recent if c >= 5.0) / len(recent)
        std = np.std(recent)

        if std > 3.5:
            self.regime = "volatile"
            self.regime_confidence = min(0.9, std / 5.0)
        elif low_ratio >= 0.60:
            self.regime = "bearish"
            self.regime_confidence = min(0.9, low_ratio)
        elif high_ratio >= 0.35:
            self.regime = "bullish"
            self.regime_confidence = min(0.9, high_ratio)
        else:
            self.regime = "neutral"
            self.regime_confidence = 0.5

        return self.regime

    def predict_win_probability(self, target: float) -> float:
        """Predict probability that next crash >= target using empirical analysis"""
        if len(self.crash_history) < 10:
            return hash_utils.theoretical_win_probability(target)

        data = list(self.crash_history)

        empirical_p = sum(1 for c in data if c >= target) / len(data)
        theoretical_p = hash_utils.theoretical_win_probability(target)

        edge = empirical_p - theoretical_p

        confidence = min(0.9, len(data) / 100.0)

        adaptive_p = theoretical_p + edge * confidence

        if self.regime == "bearish":
            adaptive_p *= 0.95
        elif self.regime == "bullish":
            adaptive_p *= 1.05
        elif self.regime == "volatile":
            adaptive_p *= 0.90

        recent = data[-5:]
        if all(c < 1.5 for c in recent):
            adaptive_p = min(adaptive_p * 1.1, 0.95)
        elif all(c >= 3.0 for c in recent):
            adaptive_p = max(adaptive_p * 0.9, 0.3)

        return max(0.1, min(0.99, adaptive_p))

    def find_optimal_target(self, min_target: float = 1.10, max_target: float = 3.00, step: float = 0.05) -> tuple:
        """Find target that maximizes expected value"""
        best_target = 1.42
        best_ev = -999

        for target in np.arange(min_target, max_target + step, step):
            p_win = self.predict_win_probability(target)
            if p_win < 0.3:
                continue
            b = target - 1.0
            ev = p_win * b - (1 - p_win)

            if self.regime == "volatile":
                ev *= 0.85

            if ev > best_ev:
                best_ev = ev
                best_target = target

        return best_target, best_ev

    def calculate_entry_score(self) -> int:
        """Calculate 0-100 entry score"""
        if len(self.crash_history) < 20:
            return 30

        score = 50

        regime = self.detect_regime()
        if regime == "bullish":
            score += 15
        elif regime == "bearish":
            score -= 10
        elif regime == "volatile":
            score -= 5

        recent = list(self.crash_history)[-10:]

        low_streak = sum(1 for c in recent[-5:] if c <= 1.5)
        if low_streak >= 4:
            score += 12
        elif low_streak >= 3:
            score += 6

        high_streak = sum(1 for c in recent[-5:] if c >= 5.0)
        if high_streak >= 3:
            score -= 12
        elif high_streak >= 2:
            score -= 6

        last = recent[-1]
        if last >= 20:
            score -= 15
        elif last >= 10:
            score -= 8
        elif last < 1.1:
            score += 5
        elif last < 1.3:
            score += 3

        try:
            std = np.std([min(c, 15) for c in recent[:10]])
            if std < 0.8:
                score += 5
            elif std > 3.0:
                score -= 5
        except:
            pass

        score += int(self.regime_confidence * 10)

        best_target, ev = self.find_optimal_target()
        if ev > 0.1:
            score += 10
        elif ev < 0:
            score -= 10

        return max(0, min(100, int(score)))

    def analyze(self) -> dict:
        """Comprehensive market analysis"""
        self.detect_regime()

        analysis = {
            'regime': self.regime,
            'regime_confidence': round(self.regime_confidence, 3),
            'total_samples': len(self.crash_history),
            'entry_score': self.calculate_entry_score(),
            'regime_bearish_p': 1.0 if self.regime == "bearish" else 0.0,
            'regime_bullish_p': 1.0 if self.regime == "bullish" else 0.0,
        }

        targets = TRAINING_TARGETS
        analysis['target_predictions'] = {}

        for t in targets:
            p_win = self.predict_win_probability(t)
            b = t - 1.0
            ev = p_win * b - (1 - p_win)
            analysis['target_predictions'][t] = {
                'p_win': round(p_win, 4),
                'ev': round(ev, 4),
                'theoretical_p': round(hash_utils.theoretical_win_probability(t), 4),
                'edge': round(p_win - hash_utils.theoretical_win_probability(t), 4)
            }

        best_target, best_ev = self.find_optimal_target()
        analysis['best_target'] = best_target
        analysis['best_ev'] = round(best_ev, 4)
        analysis['recommended_target'] = best_target if best_ev > 0 else 1.20

        analysis['features'] = self.get_features()

        return analysis

    def should_bet(self, threshold: int = 55) -> tuple:
        """Determine if we should bet"""
        score = self.calculate_entry_score()

        if score < threshold:
            return False, score, "SKIP"

        if self.regime == "volatile" and self.regime_confidence > 0.7:
            return False, score, "SKIP"

        best_target, ev = self.find_optimal_target()
        if ev < 0.01:
            return False, score, "SKIP"

        if score >= threshold:
            return True, score, "BET"

        return False, score, "OBSERVE"


model = StatisticalModel()