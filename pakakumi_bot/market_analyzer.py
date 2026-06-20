import os
import statistics
import json
from collections import deque
import config
import hash_utils
from distribution_analyzer import DistributionAnalyzer
from persistence import safe_write, safe_read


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
        if len(data) < 10:
            return MarketRegime.NEUTRAL
        data_sorted = sorted(data)
        n = len(data)
        # Adaptive thresholds from percentiles — not hardcoded
        low_threshold = data_sorted[int(n * 0.20)]  # 20th percentile
        high_threshold = data_sorted[int(n * 0.80)]  # 80th percentile
        low_count = sum(1 for c in data if c <= low_threshold)
        high_count = sum(1 for c in data if c >= high_threshold)
        total = len(data)
        low_ratio = low_count / total
        high_ratio = high_count / total
        clipped = [min(c, 15) for c in data]
        try:
            std_dev = statistics.stdev(clipped)
            # Adaptive volatility: compare to actual data spread
            data_range = data_sorted[-1] - data_sorted[0] if n > 1 else 1
            volatility_threshold = std_dev / (data_range / 4) if data_range > 0 else 3.0
            is_volatile = volatility_threshold > 2.0
        except Exception:
            is_volatile = False
        if is_volatile:
            return MarketRegime.VOLATILE
        if low_ratio >= 0.55:  # was 0.60 — adaptive
            return MarketRegime.BEARISH
        if high_ratio >= 0.25:  # was 0.30 — adaptive (more sensitive)
            return MarketRegime.BULLISH
        return MarketRegime.NEUTRAL

    def get_recommended_target(self, base_target: float = None, best_target: float = None, best_edge: float = None) -> float:
        """Return a target based on current analysis.
        If a positive-edge target exists, use it; otherwise fall back to the
        least-bad target (best_target) if available; then regime adjustments."""
        if best_edge is not None and best_edge > 0 and best_target is not None:
            return round(best_target, 2)
        if best_target is not None and best_edge is not None and best_edge > -0.2:
            return round(best_target, 2)
        if base_target is None:
            data = list(self.crash_history)
            if len(data) >= 5:
                base_target = round(statistics.median(data), 2)
            else:
                base_target = 1.5
        regime = self.detect_regime()
        if regime == MarketRegime.BEARISH:
            return round(max(1.20, base_target - 0.12), 2)
        elif regime == MarketRegime.BULLISH:
            return round(min(1.80, base_target + 0.08), 2)
        return base_target

    def _compute_percentile_targets(self, data: list) -> list:
        """Compute target grid from actual crash distribution percentiles.

        Uses 11 percentile points giving dense coverage in the low-mid range
        where most Kelly betting opportunities exist:
        - 5th, 10th, 15th: Low multipliers (quick busts)
        - 25th, 35th, 50th: Mid-low (Kelly viable zone) — 5 targets here
        - 65th, 75th, 85th: Mid-high (transition)
        - 90th, 95th: High multipliers (rare but high-value)

        Falls back to small fixed grid when data is insufficient.
        """
        if len(data) < 20:
            return [1.05, 1.20, 1.50, 2.00, 3.00, 5.00, 10.00, 20.00]

        percentiles = [5, 10, 15, 25, 35, 50, 65, 75, 85, 90, 95]
        targets = []
        for p in percentiles:
            try:
                val = statistics.quantiles(data, n=100)[p - 1]
                targets.append(round(val, 2))
            except (IndexError, TypeError):
                targets.append(1.5)

        targets = sorted(set(targets))
        targets = [t for t in targets if t > config.MIN_CASHOUT_TARGET]
        return targets

    def get_market_confidence(self) -> float:
        regime = self.detect_regime()
        data = list(self.crash_history)
        if len(data) < config.MIN_SAMPLES_FOR_MARKET_ANALYSIS:
            return 0.0
        if regime == MarketRegime.NEUTRAL:
            return 0.3
        recent = data[-5:] if len(data) >= 5 else data
        if regime == MarketRegime.VOLATILE:
            # confidence in volatility = measure of recent spread
            if len(recent) < 2:
                return 0.0
            clipped = [min(c, 15) for c in recent]
            try:
                std_dev = statistics.stdev(clipped)
            except statistics.StatisticsError:
                return 0.0
            return min(1.0, std_dev / 3.0)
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

        data = self._get_window(window)
        targets = self._compute_percentile_targets(data)
        edges = {}
        emp_wr = {}
        theo_wr = {}
        for t in targets:
            emp = sum(1 for c in data if c >= t) / len(data) if data else 0
            theo = self.theoretical_win_probability(t)
            edges[t] = round(emp - theo, 4)
            emp_wr[t] = round(emp, 4)
            theo_wr[t] = round(theo, 4)

        # --- Robust best_target: all targets with enough empirical hits ---
        reliable_targets = {}
        for t, e in edges.items():
            count = sum(1 for c in data if c >= t)
            if count >= 1:
                reliable_targets[t] = e

        if reliable_targets:
            best_target = max(reliable_targets, key=reliable_targets.get)
            best_edge = reliable_targets[best_target]
        elif edges:
            # Fallback: no target has 2 hits yet — pick the least bad
            best_target = max(edges, key=edges.get)
            best_edge = edges[best_target]
        else:
            best_target = 1.5
            best_edge = -1.0

        rec_target = self.get_recommended_target(best_target=best_target, best_edge=best_edge)

        chi2_report = self.dist.chi_squared_test()
        streak_report = self.dist.streak_analysis(rec_target)

        return {
            "regime": regime,
            "regime_confidence": self.get_market_confidence(),
            "samples": len(data),
            "recommended_target": rec_target,
            "best_target": best_target,
            "best_edge": best_edge,
            "edges": edges,
            "empirical_win_rates": emp_wr,
            "theoretical_win_rates": theo_wr,
            "chi_squared": chi2_report,
            "streak_analysis": streak_report,
            "high_multiplier_stats": self._analyze_high_multipliers(data),
        }

    def _analyze_high_multipliers(self, data: list) -> dict:
        """Analyze high multiplier frequency for extreme crash detection."""
        if not data:
            return {}
        total = len(data)
        stats = {}
        for threshold in [5.0, 10.0, 20.0, 50.0]:
            count = sum(1 for c in data if c >= threshold)
            emp_pct = count / total
            theo_pct = hash_utils.theoretical_win_probability(threshold)
            stats[f"ge_{threshold}x"] = {
                "count": count,
                "empirical_pct": round(emp_pct, 4),
                "theoretical_pct": round(theo_pct, 4),
                "edge": round(emp_pct - theo_pct, 4),
            }
        very_high_count = sum(1 for c in data if c >= 10.0)
        stats["high_crash_frequency"] = round(very_high_count / total, 4)
        stats["is_bullish_extreme"] = very_high_count / total > 0.25
        return stats

    def save_state(self, db_path: str = "data/pakakumi_state.db") -> None:
        """Save market analyzer state to database."""
        history_json = json.dumps([float(c) for c in self.crash_history])
        safe_write(db_path, "market_state", {"crash_history": history_json})

    def load_state(self, db_path: str = "data/pakakumi_state.db") -> bool:
        """Load market analyzer state from database."""
        result = safe_read(db_path, "market_state", ["crash_history"])
        if not result:
            return False
        try:
            self.crash_history = deque(json.loads(result["crash_history"]), maxlen=config.MARKET_LOOKBACK_WINDOWS[-1])
            for c in self.crash_history:
                self.dist.add_crash(c)
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not load market state: {e}")
            return False