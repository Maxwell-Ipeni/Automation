"""
Trend analysis for crash-game adaptive targeting.
Implements trading-style indicators to respond to 'momentum',
'volatility' and 'streaks' in recent crash history.
"""
from collections import deque
import math
from typing import Tuple, Optional


class TrendAnalyzer:
    """
    Technical-analysis-style crash-predictor.
    Uses purely historical crash data — no fundamental edge against
    the house, but adapts target to recent variance.
    """

    def __init__(self, window: int = 30):
        self.window = window
        self.crash_history: deque = deque(maxlen=window * 3)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def add_crash(self, crash: float) -> None:
        self.crash_history.append(crash)

    def _slice(self, n: int) -> list:
        return list(self.crash_history)[-n:] if len(self.crash_history) >= n else list(self.crash_history)

    def _mean(self, data: list) -> float:
        return sum(data) / len(data) if data else 1.5

    def _stdev(self, data: list) -> float:
        if len(data) < 2:
            return 0.5
        m = self._mean(data)
        return math.sqrt(sum((x - m) ** 2 for x in data) / len(data))

    # ------------------------------------------------------------------
    # indicators
    # ------------------------------------------------------------------
    def sma(self, n: int) -> float:
        data = self._slice(n)
        return self._mean(data)

    def ema(self, n: int) -> float:
        data = self._slice(n)
        if not data:
            return 1.5
        alpha = 2.0 / (n + 1)
        val = data[0]
        for x in data[1:]:
            val = alpha * x + (1 - alpha) * val
        return val

    def volatility(self, n: int) -> float:
        return self._stdev(self._slice(n))

    def momentum(self, short: int = 5, long_: int = 20) -> float:
        s = self.sma(short)
        l = self.sma(long_)
        return (s - l) / l if l > 0 else 0.0

    def rsi(self, n: int = 14) -> float:
        """RSI-adapted: count up-moves vs down-moves in last n crashes."""
        data = self._slice(n + 1)
        if len(data) < 2:
            return 50.0
        up = sum(1 for i in range(1, len(data)) if data[i] > data[i - 1])
        down = len(data) - 1 - up
        if down == 0:
            return 100.0
        rs = up / down
        return 100.0 - (100.0 / (1.0 + rs))

    def bollinger(self, n: int = 20, k: float = 2.0) -> Tuple[float, float, float]:
        data = self._slice(n)
        ma = self._mean(data)
        sd = self._stdev(data)
        return ma - k * sd, ma, ma + k * sd

    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float, float]:
        ema_fast = self.ema(fast)
        ema_slow = self.ema(slow)
        macd_line = ema_fast - ema_slow
        # rough signal as EMA of MACD over last `signal` points
        hist = self._slice(signal)
        if len(hist) < signal:
            sig = macd_line * 0.5
        else:
            ema_hist = hist[0]
            for v in hist[1:]:
                ema_hist = (2.0 / (signal + 1)) * v + (1 - (2.0 / (signal + 1))) * ema_hist
            sig = ema_hist
        return macd_line, sig, macd_line - sig

    def hot_streak(self, threshold: float = 2.0, min_len: int = 3) -> int:
        """Return length of current streak of crashes >= threshold."""
        streak = 0
        for crash in reversed(self.crash_history):
            if crash >= threshold:
                streak += 1
            else:
                break
        return streak

    def cold_streak(self, threshold: float = 1.5, min_len: int = 3) -> int:
        """Return length of current streak of crashes <= threshold."""
        streak = 0
        for crash in reversed(self.crash_history):
            if crash <= threshold:
                streak += 1
            else:
                break
        return streak

    def recent_avg(self, n: int = 10) -> float:
        return self.sma(n)

    # ------------------------------------------------------------------
    # adaptive target
    # ------------------------------------------------------------------
    def suggest_target(self,
                       regime: str = "neutral",
                       regime_conf: float = 0.0,
                       coherence: float = 0.0) -> float:
        """
        Return a cashout multiplier target based on recent trends.
        No edge against the house — purely adaptive positioning.
        """
        if len(self.crash_history) < 5:
            return 1.30  # not enough data -> conservative

        n = min(self.window, len(self.crash_history))
        data = self._slice(n)

        sma20 = self.sma(20)
        ema5 = self.ema(5)
        vol = self.volatility(20)
        mom = self.momentum(5, 20)
        rsi = self.rsi(14)
        bb_low, bb_mid, bb_high = self.bollinger(n, 2.0)
        macd_line, _, _ = self.macd()

        hot = self.hot_streak(threshold=2.0)
        cold = self.cold_streak(threshold=1.5)

        # ------------------------------------------------------------------
        # base target: 90 % of recent average crash (with a floor)
        base = max(1.20, ema5 * 0.9)

        # ------------------------------------------------------------------
        # 1. trend boost / drag
        if mom > 0.05:
            base *= (1.0 + mom * 0.5)
        elif mom < -0.05:
            base *= (1.0 + mom * 0.3)   # mom is negative, so this drags down

        # 2. volatility cap
        # high recent volatility -> stay closer to mean, don't reach too far
        if vol > 2.0:
            base = min(base, sma20 + 0.3)
        elif vol < 0.8:
            # low volatility -> slightly more aggressive
            base *= 1.05

        # 3. Bollinger positioning
        if ema5 > bb_high:
            # we are above the upper band -> mean reversion likely -> scale back
            base = min(base, bb_mid * 0.95)
        elif ema5 < bb_low:
            # below lower band -> potential bounce -> nudge up slightly
            base = max(base, bb_mid * 0.85)

        # 4. RSI overbought / oversold
        if rsi > 75:
            # many recent up-moves -> expect correction -> pull target down
            base *= 0.95
        elif rsi < 25:
            # many down-moves -> dead-cat bounce chance -> nudge up
            base *= 1.05

        # 5. streak amplification
        if hot >= 3:
            base *= 1.10
        if cold >= 3:
            base *= 0.85

        # 6. regime fusion (from predictor)
        if regime == "bullish" and regime_conf > 0.5:
            base *= 1.15
        elif regime == "bearish" and regime_conf > 0.5:
            base *= 0.85

        # 7. coherence bonus
        if coherence > 0.6:
            base *= 1.05

        # ------------------------------------------------------------------
        # sanity bounds
        base = max(1.20, min(base, 10.0))
        return round(base, 2)
