"""
Blended crash predictor — combines three complementary signals:
  1. Quant   : OnlineCrashPredictor (log-space SGD, EMA-smoothed)
  2. Trend   : TrendAnalyzer (SMA/EMA/RSI/BB/MACD/streaks)
  3. Extremes: High-Multiplier oracle (frequency of 10x+ events)

Output: recommended target + confidence + regime tier
"""
import math
from collections import deque
from typing import Tuple, Optional
import numpy as np

from quant_prediction import OnlineCrashPredictor
from trend_analyzer import TrendAnalyzer


class ExtremeOracle:
    """
    Tracks frequency of high-multiplier crashes (>=10x) and estimates
    the conditional probability that the next crash is also a high event.
    Uses a simple EWMA rate with regime memory.
    """

    def __init__(self, window: int = 100, threshold: float = 10.0):
        self.window = window
        self.threshold = threshold
        self.history: deque = deque(maxlen=window)
        self.rate_ewma = 0.05  # prior: ~5% base rate
        self.ewma_decay = 0.95

    def add_crash(self, crash: float):
        self.history.append(crash)
        is_extreme = 1.0 if crash >= self.threshold else 0.0
        self.rate_ewma = self.ewma_decay * self.rate_ewma + (1 - self.ewma_decay) * is_extreme

    def p_extreme(self) -> float:
        """Probability next crash >= threshold."""
        return max(0.01, min(0.5, self.rate_ewma))

    def suggest_multiplier_boost(self) -> float:
        """Return a target multiplier boost when conditions favor extremes."""
        p = self.p_extreme()
        # Boost is proportional to extreme probability
        # If p=10%, boost ~1.15x; if p=30%, boost ~1.5x
        if p < 0.05:
            return 1.0
        return 1.0 + (p ** 0.5) * 1.5


class BlendedPredictor:
    """
    Combines Quant + Trend + ExtremeOracle into a unified target recommendation.

    Strategy:
      base_target  = Quant.predict()   [online SGD, log-space, EMA-smoothed]
      trend_adj    = Trend.suggest_target()  [technical analysis heuristics]
      extreme_boost= ExtremeOracle.suggest_multiplier_boost()  [rare-event flag]
      final_target = clamp(base * trend_weight + trend * (1-trend_weight)) * extreme_boost

    Confidence is the geometric mean of all three confidence signals.
    """

    def __init__(
        self,
        window: int = 50,
        quant_lr: float = 0.005,
        trend_window: int = 30,
        extreme_window: int = 100,
        extreme_threshold: float = 10.0,
    ):
        self.quant = OnlineCrashPredictor(window=window, learning_rate=quant_lr)
        self.trend = TrendAnalyzer(window=trend_window)
        self.extreme = ExtremeOracle(window=extreme_window, threshold=extreme_threshold)

        self.quant_weight = 0.5   # how much to trust quant vs trend
        self._last_target = 1.5
        self._last_confidence = 0.1

    def add_crash(self, crash: float):
        self.quant.add_crash(crash)
        self.trend.add_crash(crash)
        self.extreme.add_crash(crash)

    def update(self, actual_crash: float):
        self.quant.update(actual_crash)
        self.extreme.add_crash(actual_crash)

    def predict(self) -> Tuple[float, float, dict]:
        """
        Returns (target, confidence, info_dict).
        info_dict has breakdown of each signal for transparency.
        """
        q_pred, q_conf = self.quant.predict()
        t_target, t_conf, t_info = self.trend_predict()
        e_boost = self.extreme.suggest_multiplier_boost()
        e_conf = self.extreme.p_extreme() * 2  # scale to [0,1]

        # Blend quant + trend targets
        # Use higher quant_weight when trend is uncertain (flat RSI ~50)
        if 40 <= t_info.get("rsi", 50) <= 60 and t_info.get("streak", 0) == 0:
            wq = 0.65  # quant dominates in neutral territory
        elif t_info.get("streak", 0) >= 3:
            wq = 0.35  # trend/streak dominates
        else:
            wq = 0.50

        blended_target = wq * q_pred + (1 - wq) * t_target

        # Apply extreme boost
        final_target = blended_target * e_boost

        # Clamp to sensible range
        final_target = max(1.10, min(50.0, final_target))

        # Confidence: geometric mean of three signals
        confidence = (q_conf * t_conf * e_conf) ** (1/3)

        self._last_target = final_target
        self._last_confidence = confidence

        info = {
            "quant_target": round(q_pred, 3),
            "quant_conf": round(q_conf, 3),
            "trend_target": round(t_target, 3),
            "trend_conf": round(t_conf, 3),
            "rsi": t_info.get("rsi", 50),
            "hot_streak": t_info.get("hot_streak", 0),
            "cold_streak": t_info.get("cold_streak", 0),
            "extreme_boost": round(e_boost, 3),
            "p_extreme": round(self.extreme.p_extreme(), 3),
            "blend_weight_quant": wq,
            "regime": t_info.get("regime", "neutral"),
        }

        return final_target, confidence, info

    def trend_predict(self) -> Tuple[float, float, dict]:
        """Wrap TrendAnalyzer.suggest_target() to also return confidence."""
        ta = self.trend
        rsi = ta.rsi(14)
        hot = ta.hot_streak()
        cold = ta.cold_streak()

        if len(ta.crash_history) < 5:
            return 1.5, 0.1, {"rsi": 50, "streak": 0, "hot_streak": 0, "cold_streak": 0, "regime": "neutral"}

        # Regime from RSI
        if rsi > 65:
            regime = "bullish"
        elif rsi < 35:
            regime = "bearish"
        else:
            regime = "neutral"

        # Trend confidence: high when indicators agree
        vol = ta.volatility(20)
        mom = ta.momentum(5, 20)
        indicators_agree = (mom > 0 and rsi > 55) or (mom < 0 and rsi < 45)
        t_conf = 0.3 if vol > 2.5 else (0.85 if indicators_agree and vol < 1.5 else 0.5)

        target = ta.suggest_target(regime=regime, regime_conf=t_conf, coherence=t_conf)

        return target, t_conf, {
            "rsi": rsi,
            "streak": hot - cold,
            "hot_streak": hot,
            "cold_streak": cold,
            "regime": regime,
        }

    def get_stats(self) -> dict:
        """Return diagnostic info for the last prediction."""
        return {
            "target": self._last_target,
            "confidence": self._last_confidence,
            "quant_stats": self.quant.get_weights(),
            "extreme_rate": round(self.extreme.rate_ewma, 4),
        }