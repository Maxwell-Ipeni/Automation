import numpy as np
import logging
import hash_utils
import config
from statistical_model import StatisticalModel

logger = logging.getLogger(__name__)


class DynamicTargetOptimizer:
    """
    Replaces fixed 3-tier targets with dynamic target calculation
    based on market regime, model predictions, and expected value optimization
    """

    def __init__(self):
        self.model = StatisticalModel()
        self.min_target = 1.10
        self.max_target = config.MAX_TARGET_NORMAL
        self.default_target = 1.5
        self.last_target = 1.5

    def add_crash(self, crash: float):
        self.model.add_crash(crash)

    def get_target(self, entry_score: int = 60, regime: str = "neutral",
                   regime_confidence: float = 0.5, fusion_confidence: float = 0.5,
                   consecutive_losses: int = 0, drawdown: float = 0.0) -> dict:
        """
        Calculate optimal target based on:
        - Statistical model predictions
        - Market regime
        - Entry confidence
        - Risk management
        """

        base_target = self.default_target
        analysis = self.model.analyze()

        model_best_target = analysis.get('best_target', 1.5)
        model_best_ev = analysis.get('best_ev', 0)
        recommended = analysis.get('recommended_target', 1.5)

        regime_adjustment = 0.0
        if regime == "bullish":
            regime_adjustment = 0.08
        elif regime == "bearish":
            regime_adjustment = -0.10
        elif regime == "volatile":
            regime_adjustment = -0.15

        confidence_multiplier = 0.5 + fusion_confidence * 0.5

        adjusted_target = model_best_target + regime_adjustment
        adjusted_target = max(self.min_target, min(self.max_target, adjusted_target))

        if consecutive_losses >= 3:
            adjusted_target = min(adjusted_target, 1.20)
        elif consecutive_losses >= 2:
            adjusted_target = min(adjusted_target, 1.35)

        if drawdown > 0.10:
            adjusted_target = min(adjusted_target, 1.20)
        elif drawdown > 0.05:
            adjusted_target = min(adjusted_target, 1.35)

        if entry_score < 50:
            adjusted_target = min(adjusted_target, 1.20)
        elif entry_score < 65:
            adjusted_target = min(adjusted_target, 1.35)
        elif entry_score >= 75:
            adjusted_target = max(adjusted_target, 1.50)

        safety_floor = 1.10
        safety_cap = 2.50 if fusion_confidence > 0.6 else 2.00

        final_target = max(safety_floor, min(safety_cap, round(adjusted_target, 2)))

        p_win = self.model.predict_win_probability(final_target)
        b = final_target - 1.0
        ev = p_win * b - (1 - p_win) * 1.0

        theoretical_p = hash_utils.theoretical_win_probability(final_target)
        edge = p_win - theoretical_p

        tiers = [
            {"name": "conservative", "target": 1.10, "p_win": self.model.predict_win_probability(1.10), "risk": "low"},
            {"name": "safe", "target": 1.20, "p_win": self.model.predict_win_probability(1.20), "risk": "low"},
            {"name": "normal", "target": 1.35, "p_win": self.model.predict_win_probability(1.35), "risk": "medium"},
            {"name": "target", "target": final_target, "p_win": p_win, "risk": "medium"},
            {"name": "aggressive", "target": 1.80, "p_win": self.model.predict_win_probability(1.80), "risk": "high"},
            {"name": "bold", "target": 2.20, "p_win": self.model.predict_win_probability(2.20), "risk": "high"},
        ]

        for tier in tiers:
            t = tier["target"]
            tier["ev"] = tier["p_win"] * (t - 1) - (1 - tier["p_win"])
            tier["kelly_fraction"] = hash_utils.kelly_fraction(t) if t > 1 else 0

        best_tier = min(tiers, key=lambda x: x["target"] if x["ev"] > 0 else 999)

        self.last_target = final_target

        return {
            "target": final_target,
            "p_win": round(p_win, 4),
            "ev": round(ev, 4),
            "edge": round(edge, 4),
            "theoretical_p": round(theoretical_p, 4),
            "regime": regime,
            "regime_confidence": regime_confidence,
            "entry_score": entry_score,
            "fusion_confidence": fusion_confidence,
            "model_best_target": model_best_target,
            "model_best_ev": round(model_best_ev, 4),
            "consecutive_losses": consecutive_losses,
            "drawdown": drawdown,
            "tiers": tiers,
            "recommended_tier": best_tier["name"],
            "analysis": analysis
        }

    def get_bet_amount(self, balance: float, target: float, p_win: float,
                       confidence: float = 0.5, max_bet_pct: float = 0.05) -> float:
        """Calculate bet amount using modified Kelly Criterion"""

        if p_win < 0.5:
            return 0

        b = target - 1.0
        kelly = (p_win * b - (1 - p_win)) / b if b > 0 else 0
        kelly = max(0, min(kelly, max_bet_pct))

        adjusted_kelly = kelly * confidence

        amount = balance * adjusted_kelly

        min_bet = config.MIN_BET
        max_bet = min(config.MAX_BET, balance * 0.1)

        return max(min_bet, min(amount, max_bet))

    def should_enter(self, entry_score: int = 60, fusion_conf: float = 0.5,
                     regime: str = "neutral", chi2_rejected: bool = False,
                     consecutive_losses: int = 0) -> tuple:
        """Determine if we should enter a bet"""

        if chi2_rejected:
            return False, "chi2_rejected"

        if consecutive_losses >= 5:
            return False, "max_consecutive_losses"

        if entry_score < 50:
            return False, "low_score"

        if regime == "volatile" and fusion_conf > 0.7:
            return False, "volatile_regime"

        analysis = self.model.analyze()
        best_target, ev = self.model.find_optimal_target()

        if ev < 0.005:
            return False, "negative_ev"

        if entry_score >= 60 and ev > 0.01:
            return True, "enter"

        return False, "below_threshold"

    def analyze_opportunity(self) -> dict:
        """Analyze current market opportunity"""
        analysis = self.model.analyze()
        should_bet, score, action = self.model.should_bet()

        opportunity_score = 0
        reasons = []

        if action == "BET":
            opportunity_score += 40

        analysis_result = self.model.analyze()
        if analysis_result.get('best_ev', 0) > 0.1:
            opportunity_score += 20
            reasons.append("positive_ev")

        if analysis_result.get('regime') == "bullish":
            opportunity_score += 15
            reasons.append("bullish_regime")

        if analysis_result.get('regime_confidence', 0) > 0.6:
            opportunity_score += 10
            reasons.append("high_confidence")

        recent = list(self.model.crash_history)[-5:] if self.model.crash_history else []
        if len(recent) >= 3 and all(c < 1.5 for c in recent):
            opportunity_score += 15
            reasons.append("cold_streak_boost")

        if len(recent) >= 3 and all(c >= 2.0 for c in recent):
            opportunity_score -= 20
            reasons.append("hot_streak_penalty")

        return {
            "opportunity_score": min(100, opportunity_score),
            "action": action,
            "entry_score": score,
            "reasons": reasons,
            "analysis": analysis_result
        }


optimizer = DynamicTargetOptimizer()