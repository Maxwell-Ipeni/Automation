import time
import statistics
import config
import hash_utils
from market_analyzer import MarketAnalyzer
from quantum_state import QuantumMarketState, AmplitudeEstimation
from distribution_analyzer import DistributionAnalyzer
from prediction_fusion import (
    PredictionFusion,
    TickPatternPredictor,
    MarketRegimePredictor,
    StreakPredictor,
    QuantumStatePredictor,
    BayesianPredictor,
    DistributionPredictor,
)


class Action:
    SKIP = "SKIP"
    OBSERVE = "OBSERVE"
    BET = "BET"
    pass


class PatternSeverity:
    INFO = 0
    WARNING = 1
    HIGH = 2
    CRITICAL = 3


class Predictor:
    def __init__(self):
        self.crash_history = []
        self.tick_deltas = []
        self.cashout_count = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.total_losses = 0
        self.total_wins = 0
        self.rounds_observed = 0

        self.active_patterns = []
        self.highest_severity = PatternSeverity.INFO
        self.current_multiplier = 0.0
        self.phase = "idle"

        self.market = MarketAnalyzer()
        self.dist_analyzer = DistributionAnalyzer()
        self.qstate = QuantumMarketState()
        self.fusion = PredictionFusion()
        self.amplitude_est = AmplitudeEstimation(n_oracles=6)

        self.last_market_analysis = {}
        self.last_fusion_result = {}
        self.last_chi2_report = {}
        self.last_streak_report = {}

    def exact_win_probability(self, target: float = None) -> float:
        if target is None:
            target = config.CASHOUT_TARGET
        return hash_utils.theoretical_win_probability(target)

    def bayesian_win_probability(self, target: float = None) -> float:
        if target is None:
            target = config.CASHOUT_TARGET
        return hash_utils.win_probability_with_bayesian_update(
            target, self.total_wins, self.total_losses
        )

    def kelly_fraction(self, target: float = None) -> float:
        if target is None:
            target = config.CASHOUT_TARGET
        return hash_utils.kelly_fraction(target)

    def add_crash(self, multiplier: float):
        self.crash_history.append(multiplier)
        if len(self.crash_history) > config.HISTORY_SIZE:
            self.crash_history.pop(0)
        self.market.add_crash(multiplier)
        self.dist_analyzer.add_crash(multiplier)
        self.qstate.update(multiplier, self.crash_history)

    def record_tick_delta(self, delta_ms: float):
        self.tick_deltas.append(delta_ms)
        if len(self.tick_deltas) > 200:
            self.tick_deltas.pop(0)

    def record_cashout(self):
        self.cashout_count += 1

    def set_multiplier(self, mult: float):
        self.current_multiplier = mult

    def reset_round(self):
        self.tick_deltas.clear()
        self.cashout_count = 0
        self.active_patterns.clear()
        self.highest_severity = PatternSeverity.INFO
        self.current_multiplier = 0.0

    def _check_p1_tick_leak(self):
        if len(self.tick_deltas) < 2:
            return PatternSeverity.INFO, None
        if any(d <= config.P1_TICK_LEAK_THRESHOLD_MS for d in self.tick_deltas[-3:]):
            return PatternSeverity.CRITICAL, "P1: Micro-delta tick leak detected"
        return PatternSeverity.INFO, None

    def _check_p2_consecutive_profits(self):
        if len(self.tick_deltas) < config.P2_CONSECUTIVE_PROFITS:
            return PatternSeverity.INFO, None
        recent = self.tick_deltas[-config.P2_CONSECUTIVE_PROFITS:]
        if all(d <= config.CRASH_IMMINENT_THRESHOLD_MS for d in recent) and self.cashout_count == 0:
            return PatternSeverity.HIGH, "P2: Consecutive profits with no cashouts"
        return PatternSeverity.INFO, None

    def _check_p3_no_cashouts(self):
        if self.cashout_count == 0 and len(self.tick_deltas) >= 5:
            return PatternSeverity.HIGH, "P3: No cashouts this round"
        return PatternSeverity.INFO, None

    def _check_p4_dead_air(self, round_active, has_ticks):
        if round_active and not has_ticks and len(self.tick_deltas) == 0:
            return PatternSeverity.CRITICAL, "P4: Dead air — no events since round start"
        return PatternSeverity.INFO, None

    def _check_p5_early_profit(self):
        if len(self.tick_deltas) == 1 and self.tick_deltas[0] <= config.P5_EARLY_PROFIT_THRESHOLD_MS:
            return PatternSeverity.WARNING, "P5: Early first profit"
        return PatternSeverity.INFO, None

    def _check_p6_tight_crash_delta(self):
        if len(self.tick_deltas) >= 2 and self.tick_deltas[-1] <= config.P6_TIGHT_CRASH_DELTA_MS:
            return PatternSeverity.INFO, "P6: Tight crash delta"
        return PatternSeverity.INFO, None

    def scan_patterns(self, round_active=False):
        self.active_patterns.clear()
        self.highest_severity = PatternSeverity.INFO
        if self.current_multiplier < config.MIN_MULTIPLIER_FOR_SIGNALS:
            return []
        for check in [
            self._check_p1_tick_leak,
            self._check_p2_consecutive_profits,
            self._check_p3_no_cashouts,
            lambda: self._check_p4_dead_air(round_active, len(self.tick_deltas) > 0),
            self._check_p5_early_profit,
            self._check_p6_tight_crash_delta,
        ]:
            severity, msg = check()
            if msg:
                self.active_patterns.append((severity, msg))
                if severity > self.highest_severity:
                    self.highest_severity = severity
        return self.active_patterns

    def market_study_score(self):
        analysis = self.market.analyze()
        self.last_market_analysis = analysis
        self.last_chi2_report = analysis.get("chi_squared", {})
        self.last_streak_report = analysis.get("streak_analysis", {})
        score = 50
        regime = analysis["regime"]
        if regime == "bullish":
            score += 15
        elif regime == "bearish":
            score -= 10
        elif regime == "volatile":
            score -= 5
        edges = analysis["edges"]
        if edges:
            best_edge = max(edges.values())
            score += int(best_edge * 50)
        score += int(analysis["regime_confidence"] * 10)
        return max(0, min(100, score)), analysis

    def run_fusion(self):
        self.fusion.clear()
        tick_pred = TickPatternPredictor()
        market_pred = MarketRegimePredictor()
        streak_pred = StreakPredictor()
        qs_pred = QuantumStatePredictor()
        bayes_pred = BayesianPredictor()
        dist_pred = DistributionPredictor()

        sig_tick = tick_pred.evaluate(
            self.highest_severity, self.cashout_count, self.tick_deltas
        )
        regime = self.last_market_analysis.get("regime", "neutral")
        regime_conf = self.last_market_analysis.get("regime_confidence", 0)
        sig_market = market_pred.evaluate(regime, regime_conf)

        sig_streak = streak_pred.evaluate(
            self.consecutive_losses, self.consecutive_wins, len(self.crash_history)
        )

        sig_qs = qs_pred.evaluate(self.qstate)

        bayes_p = self.bayesian_win_probability()
        target = config.CASHOUT_TARGET
        sig_bayes = bayes_pred.evaluate(bayes_p, target)

        sig_dist = dist_pred.evaluate(self.last_chi2_report, self.last_streak_report)

        for sig in [sig_tick, sig_market, sig_streak, sig_qs, sig_bayes, sig_dist]:
            self.fusion.register_oracle(sig.name, sig)

        self.amplitude_est.set_oracle(0, sig_tick.confidence, 1 if sig_tick.is_bet_signal() else -1)
        self.amplitude_est.set_oracle(1, sig_market.confidence, 1 if sig_market.is_bet_signal() else -1)
        self.amplitude_est.set_oracle(2, sig_streak.confidence, 1 if sig_streak.is_bet_signal() else -1)
        self.amplitude_est.set_oracle(3, sig_qs.confidence, 1 if sig_qs.is_bet_signal() else -1)
        self.amplitude_est.set_oracle(4, sig_bayes.confidence, 1 if sig_bayes.is_bet_signal() else -1)
        self.amplitude_est.set_oracle(5, sig_dist.confidence, 1 if sig_dist.is_bet_signal() else -1)

        fusion_result = self.fusion.amplitude_fusion()
        self.last_fusion_result = fusion_result
        return fusion_result

    def round_entry_score(self):
        if len(self.crash_history) < config.MIN_ROUNDS_FOR_BET:
            return 30, Action.OBSERVE
        score = 50
        signals = []
        market_score, analysis = self.market_study_score()
        score = (score + market_score) // 2

        recent = (
            self.crash_history[-10:]
            if len(self.crash_history) >= 10
            else self.crash_history
        )
        low_streak = sum(1 for c in recent[-5:] if c <= 1.5)
        high_streak = sum(1 for c in recent[-5:] if c >= 5.0)
        if low_streak >= 4:
            score += 12
            signals.append("cold_streak")
        elif low_streak >= 3:
            score += 6
            signals.append("mild_cold")
        if high_streak >= 3:
            score -= 12
            signals.append("hot_streak")
        elif high_streak >= 2:
            score -= 6
            signals.append("mild_hot")

        last_crash = self.crash_history[-1] if self.crash_history else 0
        if last_crash >= config.SKIP_AFTER_HIGH_CRASH:
            score -= 15
            signals.append("extreme_crash")
        elif last_crash >= 10:
            score -= 8
            signals.append("high_crash")
        elif last_crash < 1.1:
            score += 5
            signals.append("instant_bust")
        elif last_crash < 1.3:
            score += 3
            signals.append("low_crash")

        clipped = [min(c, 15) for c in recent[:10]]
        if len(clipped) >= 5:
            try:
                std = statistics.stdev(clipped)
                if std < 0.8:
                    score += 5
                    signals.append("stable")
                elif std > 3.0:
                    score -= 5
                    signals.append("volatile")
            except statistics.StatisticsError:
                pass

        if self.consecutive_losses >= 3:
            penalty = min(30, config.COOLDOWN_MULTIPLIER * self.consecutive_losses * 5)
            score -= penalty
            signals.append(f"cooldown_{self.consecutive_losses}")
        elif self.consecutive_losses >= 2:
            score -= 8
            signals.append("loss_streak")
        if self.consecutive_wins >= 5:
            score -= 5
            signals.append("win_streak_reversion")

        qs_conf = self.qstate.confidence()
        score += int(qs_conf * 15)
        if qs_conf > 0.6:
            signals.append("high_qc")

        fusion_result = self.run_fusion()
        fusion_conf = fusion_result.get("confidence", 0)
        score += int(fusion_conf * 20)
        if fusion_conf > 0.55:
            signals.append("fusion_agree")

        analysis["signals"] = signals
        analysis["raw_score"] = score
        analysis["fusion"] = fusion_result
        analysis["qstate"] = self.qstate.state_dict()
        self.last_market_analysis = analysis
        score = max(0, min(100, score))

        if score >= config.BET_THRESHOLD:
            return score, Action.BET
        elif score >= 35:
            return score, Action.OBSERVE
        return score, Action.SKIP

    def get_recommendation(self) -> str:
        score, action = self.round_entry_score()
        analysis = self.last_market_analysis or {}
        regime = analysis.get("regime", "?")
        bs = analysis.get("best_target", config.CASHOUT_TARGET)
        p_win = self.exact_win_probability(bs)

        if action == Action.BET:
            return (f"BET (sc={score}) | {regime}"
                    f" | @ {bs}x (P={p_win:.1%})")
        elif action == Action.OBSERVE:
            return f"OBSERVE (sc={score}) | {regime}"
        elif action == Action.SKIP:
            return f"SKIP (sc={score}) | {regime}"
        return "IDLE"
