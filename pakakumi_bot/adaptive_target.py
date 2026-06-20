"""
Adaptive crash-target engine.
Blends three signals:
  1. Quant base   — OnlineCrashPredictor: online SGD on log(crash) features
  2. Trend adjust — TrendAnalyzer: technical indicators for regime awareness
  3. High-Mult Oracle — frequency of rare crashes (>= 10x) for tail boosting

No model claims to beat the house. Purely adaptive positioning.
"""
import math
from collections import deque
from typing import Tuple

from quant_prediction import OnlineCrashPredictor
from trend_analyzer import TrendAnalyzer


class AdaptiveTarget:
    """
    Blended adaptive target selector.
    Combines quant base prediction + trend regime adjustment + high-multiplier oracle.
    """

    def __init__(
        self,
        window: int = 50,
        quant_lr: float = 0.005,
        trend_window: int = 30,
        high_mult_threshold: float = 10.0,
        high_mult_window: int = 20,
    ):
        self.quant = OnlineCrashPredictor(window=window, learning_rate=quant_lr)
        self.trend = TrendAnalyzer(window=trend_window)
        self.high_mult_threshold = high_mult_threshold
        self.high_mult_window = high_mult_window
        self._last_crash = 1.01

    def _quant_signal(self) -> Tuple[float, float]:
        """(predicted_crash, confidence) from online SGD model."""
        return self.quant.predict()

    def _trend_signal(self) -> Tuple[float, dict]:
        """(suggested_target, indicators) from trend analyzer."""
        snap = {
            "sma20": self.trend.sma(20),
            "ema5": self.trend.ema(5),
            "rsi": self.trend.rsi(14),
            "vol": self.trend.volatility(20),
            "mom": self.trend.momentum(5, 20),
            "hot": self.trend.hot_streak(threshold=2.0),
            "cold": self.trend.cold_streak(threshold=1.5),
        }
        target = self.trend.suggest_target()
        return target, snap

    def _high_mult_oracle(self) -> Tuple[float, float]:
        recent = list(self.trend.crash_history)
        if len(recent) < 5:
            return 0.0, 0.0
        window = recent[-self.high_mult_window:]
        rate = sum(1 for c in window if c >= self.high_mult_threshold) / len(window)
        return rate, rate

    def _blend_target(
        self,
        quant_pred: float,
        quant_conf: float,
        trend_target: float,
        trend_indicators: dict,
        prob_high: float,
    ) -> float:
        hot = trend_indicators.get("hot", 0)
        cold = trend_indicators.get("cold", 0)
        rsi = trend_indicators.get("rsi", 50)
        mom = trend_indicators.get("mom", 0.0)
        vol = trend_indicators.get("vol", 1.0)

        boost = 1.0
        if prob_high > 0.30:
            boost = 1.0 + 0.5 * prob_high
        elif prob_high > 0.15:
            boost = 1.0 + 0.3 * prob_high
        elif hot >= 3:
            boost = 1.0 + 0.15 * hot
        elif cold >= 3:
            boost = 1.0 - 0.10 * cold
        elif rsi < 30:
            boost = 1.08
        elif rsi > 70:
            boost = 0.95

        if mom > 0.05:
            boost *= (1.0 + 0.5 * mom)
        elif mom < -0.05:
            boost *= (1.0 + 0.3 * mom)

        if vol > 2.5:
            boost *= 0.85
        elif vol < 0.5:
            boost *= 1.05

        # Alpha: higher conf = more weight on quant model
        alpha = max(0.1, min(0.9, quant_conf))
        blended = alpha * quant_pred + (1.0 - alpha) * trend_target
        final = blended * boost
        return max(1.20, min(20.0, final))

    def _estimate_probability(self, target: float, quant_conf: float = 0.5) -> float:
        p_theoretical = 0.99 / target
        if len(self.trend.crash_history) < 10:
            return max(0.01, min(0.98, p_theoretical))

        ema5 = self.trend.ema(5)
        ema20 = self.trend.ema(20)
        recent_mean = (ema5 + ema20) / 2.0
        ratio = target / max(recent_mean, 1.0)

        if ratio > 2.0:
            p_theoretical *= 0.65
        elif ratio > 1.5:
            p_theoretical *= 0.80
        elif ratio < 0.7:
            p_theoretical *= 1.05

        # Low quant_conf → trust theory more; high conf → keep theory (model handles direction separately)
        p = p_theoretical * (1.1 - quant_conf * 0.3)
        return max(0.01, min(0.98, p))

    def add_crash(self, crash: float):
        self._last_crash = crash
        self.quant.add_crash(crash)
        self.trend.add_crash(crash)

    def update(self, actual_crash: float):
        self.quant.update(actual_crash)
        self.trend.add_crash(actual_crash)

    def get_target(self) -> Tuple[float, float, dict]:
        quant_pred, quant_conf = self._quant_signal()
        trend_target, indicators = self._trend_signal()
        prob_high, _ = self._high_mult_oracle()

        blended = self._blend_target(
            quant_pred, quant_conf, trend_target, indicators, prob_high
        )

        target = blended * 0.97
        target = max(1.15, min(target, 15.0))

        prob = self._estimate_probability(target, quant_conf)

        info = {
            "quant_pred": round(quant_pred, 3),
            "quant_conf": round(quant_conf, 3),
            "trend_target": round(trend_target, 3),
            "indicators": {k: round(v, 3) if isinstance(v, float) else v
                           for k, v in indicators.items()},
            "prob_high": round(prob_high, 3),
            "blended_raw": round(blended, 3),
            "final_target": round(target, 3),
            "prob_win": round(prob, 4),
            "ev": round(prob * target - (1 - prob), 4),
        }
        return target, prob, info

    def reset(self):
        self.quant = OnlineCrashPredictor(window=50, learning_rate=0.005)
        self.trend = TrendAnalyzer(window=30)
        self._last_crash = 1.01