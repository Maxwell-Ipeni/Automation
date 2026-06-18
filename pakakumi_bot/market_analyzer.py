import statistics
from collections import deque
import config
import hash_utils
from distribution_analyzer import DistributionAnalyzer


class MarketRegime:
    BEARISH = "bearish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    VOLATILE = "volatile"


class MarketAnalyzer:
    def __init__(self):
        self.crash_history = deque(maxlen=config.MARKET_LOOKBACK_WINDOWS[-1])
        self.dist = DistributionAnalyzer()

    def add_crash(self, multiplier: float):
        self.crash_history.append(multiplier)
        self.dist.add_crash(multiplier)

    def _get_window(self, n: int) -> list:
        data = list(self.crash_history)
        return data[-n:] if len(data) >= n else data

    def empirical_win_probability(self, target: float, window: int = None) -> float:
        return self.dist._expected_count(0, target, len(self._get_window(window or 20)))

    def theoretical_win_probability(self, target: float) -> float:
        return hash_utils.theoretical_win_probability(target)

    def edge_at_target(self, target: float, window: int = None) -> float:
        data = self._get_window(window or 20)
        if not data:
            return 0.0
        emp = sum(1 for c in data if c >= target) / len(data)
        theo = self.theoretical_win_probability(target)
        return emp - theo

    def detect_regime(self, window: int = None) -> str:
        if window is None:
            window = config.REGIME_LOOKBACK
        data = self._get_window(window)
        if len(data) < config.MIN_SAMPLES_FOR_MARKET_ANALYSIS:
            return MarketRegime.NEUTRAL
        low_count = sum(1 for c in data if c <= 1.5)
        high_count = sum(1 for c in data if c >= 5.0)
        total = len(data)
        low_ratio = low_count / total
        high_ratio = high_count / total
        clipped = [min(c, 15) for c in data]
        try:
            std_dev = statistics.stdev(clipped)
            is_volatile = std_dev > 3.0
        except Exception:
            is_volatile = False
        if is_volatile:
            return MarketRegime.VOLATILE
        if low_ratio >= 0.60:
            return MarketRegime.BEARISH
        if high_ratio >= 0.30:
            return MarketRegime.BULLISH
        return MarketRegime.NEUTRAL

    def get_recommended_target(self, base_target: float = None) -> float:
        if base_target is None:
            base_target = config.CASHOUT_TARGET
        regime = self.detect_regime()
        if regime == MarketRegime.BEARISH:
            return round(max(1.20, base_target - 0.12), 2)
        elif regime == MarketRegime.BULLISH:
            return round(min(1.80, base_target + 0.08), 2)
        return base_target

    def get_market_confidence(self) -> float:
        regime = self.detect_regime()
        data = list(self.crash_history)
        if len(data) < config.MIN_SAMPLES_FOR_MARKET_ANALYSIS:
            return 0.0
        if regime == MarketRegime.NEUTRAL:
            return 0.3
        recent = data[-5:] if len(data) >= 5 else data
        consistent = sum(
            1 for c in recent
            if (regime == MarketRegime.BEARISH and c <= 1.5)
            or (regime == MarketRegime.BULLISH and c >= 3.0)
        )
        return consistent / len(recent)

    def analyze(self, window: int = None) -> dict:
        if window is None:
            window = config.REGIME_LOOKBACK
        regime = self.detect_regime(window)
        rec_target = self.get_recommended_target()

        targets = [1.35, 1.42, 1.50, 2.0]
        data = self._get_window(window)
        edges = {}
        emp_wr = {}
        theo_wr = {}
        for t in targets:
            emp = sum(1 for c in data if c >= t) / len(data) if data else 0
            theo = self.theoretical_win_probability(t)
            edges[t] = round(emp - theo, 4)
            emp_wr[t] = round(emp, 4)
            theo_wr[t] = round(theo, 4)

        best_target = max(edges, key=edges.get)
        chi2_report = self.dist.chi_squared_test()
        streak_report = self.dist.streak_analysis(rec_target)

        return {
            "regime": regime,
            "regime_confidence": self.get_market_confidence(),
            "samples": len(data),
            "recommended_target": rec_target,
            "best_target": best_target,
            "edges": edges,
            "empirical_win_rates": emp_wr,
            "theoretical_win_rates": theo_wr,
            "chi_squared": chi2_report,
            "streak_analysis": streak_report,
        }
