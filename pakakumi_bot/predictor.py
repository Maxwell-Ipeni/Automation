"""
Canonical Predictor — single source of truth for prediction logic.
Consolidated from the duplicate Predictor/EnhancedPredictor classes.
Uses types.Action and types.PatternSeverity to avoid conflicts.
"""
import time
import logging
import numpy as np
import config
import hash_utils
from market_analyzer import MarketAnalyzer
from quantum_state import QuantumMarketState
from distribution_analyzer import DistributionAnalyzer
from prediction_fusion import (
    PredictionFusion,
    TickPatternPredictor,
    MarketRegimePredictor,
    StreakPredictor,
    QuantumStatePredictor,
    BayesianPredictor,
    DistributionPredictor,
    HighMultiplierPredictor,
    TailRiskPredictor,
)
from game_types import Action, PatternSeverity
from mlp_predictor import MLPPredictor, extract_features

logger = logging.getLogger(__name__)


class Predictor:
    """
    Unified prediction engine.
    Combines market analysis, quantum state, statistical models,
    and multi-oracle fusion for robust crash point prediction.
    """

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
        self.mlp = MLPPredictor(min_samples=50)
        self._mlp_features = None
        self._last_balance_ratio = 1.0

        self.last_market_analysis = {}
        self.last_fusion_result = {}
        self.last_chi2_report = {}
        self.last_streak_report = {}
        self.last_ev_analysis = {}
        self.last_high_mult_stats = {}

    def exact_win_probability(self, target: float) -> float:
        """Theoretical win probability at given target (from provably fair formula)"""
        return hash_utils.theoretical_win_probability(target)

    def bayesian_win_probability(self, target: float) -> float:
        """Win probability with Bayesian update from actual win/loss record"""
        return hash_utils.win_probability_with_bayesian_update(
            target, self.total_wins, self.total_losses
        )

    def kelly_fraction(self, target: float) -> float:
        """Optimal Kelly bet fraction for given target"""
        return hash_utils.kelly_fraction(target)

    def add_crash(self, multiplier: float):
        """Record a new crash result and update all sub-components"""
        self.crash_history.append(multiplier)
        if len(self.crash_history) > config.HISTORY_SIZE:
            self.crash_history.pop(0)
        self.market.add_crash(multiplier)
        self.dist_analyzer.add_crash(multiplier)
        self.qstate.update(multiplier, self.crash_history)

    def load_full_history(self, db_path: str = None, limit: int = 10000) -> int:
        """Load historical crash data from database for model initialization"""
        import os
        if db_path is None:
            db_path = os.path.join(os.path.dirname(__file__), "pakakumi.db")
        if not os.path.exists(db_path):
            logger.info("No database found at %s, starting fresh", db_path)
            return 0
        try:
            from database import Database
            db = Database(db_path)
            rounds = db.get_round_features_for_training(limit)
            if not rounds:
                return 0

            for r in rounds:
                crash = r.get("crash_value", 1.0)
                self.add_crash(crash)

                tick_deltas = r.get("tick_deltas", [])
                if tick_deltas:
                    for td in tick_deltas[-20:]:
                        self.record_tick_delta(float(td))

                regime = r.get("regime", "neutral")
                self.last_market_analysis["regime"] = regime
                self.last_market_analysis["regime_confidence"] = r.get(
                    "regime_confidence", 0.5
                )

                streak_losses = r.get("consecutive_losses_before", 0)
                streak_wins = r.get("consecutive_wins_before", 0)
                if streak_losses > self.consecutive_losses:
                    self.consecutive_losses = streak_losses
                if streak_wins > self.consecutive_wins:
                    self.consecutive_wins = streak_wins
                self.total_losses += streak_losses
                self.total_wins += streak_wins

            logger.info("Loaded %d historical rounds into models", len(rounds))
            return len(rounds)
        except Exception as e:
            logger.warning("Could not load full history: %s", e)
            return 0

    def record_tick_delta(self, delta_ms: float):
        """Record inter-tick delta for velocity/acceleration analysis"""
        self.tick_deltas.append(delta_ms)
        if len(self.tick_deltas) > 200:
            self.tick_deltas.pop(0)

    def record_cashout(self):
        self.cashout_count += 1

    def set_multiplier(self, mult: float):
        self.current_multiplier = mult

    def reset_round(self):
        """Reset per-round state between games rounds"""
        self.tick_deltas.clear()
        self.cashout_count = 0
        self.active_patterns.clear()
        self.highest_severity = PatternSeverity.INFO
        self.current_multiplier = 0.0

    # --- Pattern checks (P1-P6) ---

    def _check_p1_tick_leak(self):
        if len(self.tick_deltas) < 2:
            return PatternSeverity.INFO, None
        if any(d <= config.P1_TICK_LEAK_THRESHOLD_MS for d in self.tick_deltas[-3:]):
            return PatternSeverity.CRITICAL, "P1: Micro-delta tick leak detected"
        return PatternSeverity.INFO, None

    def _check_p2_consecutive_profits(self):
        if len(self.tick_deltas) < config.P2_CONSECUTIVE_PROFITS:
            return PatternSeverity.INFO, None
        recent = self.tick_deltas[-config.P2_CONSECUTIVE_PROFITS :]
        if (
            all(d <= config.CRASH_IMMINENT_THRESHOLD_MS for d in recent)
            and self.cashout_count == 0
        ):
            return (
                PatternSeverity.HIGH,
                "P2: Consecutive profits with no cashouts",
            )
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
        if (
            len(self.tick_deltas) == 1
            and self.tick_deltas[0] <= config.P5_EARLY_PROFIT_THRESHOLD_MS
        ):
            return PatternSeverity.WARNING, "P5: Early first profit"
        return PatternSeverity.INFO, None

    def _check_p6_tight_crash_delta(self):
        if len(self.tick_deltas) >= 2 and self.tick_deltas[-1] <= config.P6_TIGHT_CRASH_DELTA_MS:
            return PatternSeverity.INFO, "P6: Tight crash delta"
        return PatternSeverity.INFO, None

    def scan_patterns(self, round_active=False):
        """Scan for P1-P6 mid-round patterns and return dict of name -> severity"""
        self.active_patterns.clear()
        self.highest_severity = PatternSeverity.INFO
        if self.current_multiplier < config.MIN_MULTIPLIER_FOR_SIGNALS:
            return {}
        patterns = {}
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
                name = msg.split(":")[0]
                patterns[name] = severity
                self.active_patterns.append((severity, msg))
                if severity > self.highest_severity:
                    self.highest_severity = severity
        return patterns

    # --- Market analysis ---

    def market_study_score(self):
        """Run market analysis and return a score + full analysis dict"""
        analysis = self.market.analyze()
        self.last_market_analysis = analysis
        self.last_chi2_report = analysis.get("chi_squared", {})
        self.last_streak_report = analysis.get("streak_analysis", {})
        self.last_high_mult_stats = analysis.get("high_multiplier_stats", {})
        self.last_ev_analysis = self.dist_analyzer.extreme_value_analysis()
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

    # --- Oracle fusion ---

    def run_fusion(self):
        """Run all prediction oracles and fuse their signals"""
        # Lazy-init oracle instances to avoid recreating on every call
        if not hasattr(self, '_fusion_oracles'):
            self._fusion_oracles = {
                "tick": TickPatternPredictor(),
                "market": MarketRegimePredictor(),
                "streak": StreakPredictor(),
                "qs": QuantumStatePredictor(),
                "bayes": BayesianPredictor(),
                "dist": DistributionPredictor(),
                "high_mult": HighMultiplierPredictor(),
                "tail": TailRiskPredictor(),
            }

        self.fusion.clear()

        sig_tick = self._fusion_oracles["tick"].evaluate(
            self.highest_severity, self.cashout_count, self.tick_deltas
        )
        regime = self.last_market_analysis.get("regime", "neutral")
        regime_conf = self.last_market_analysis.get("regime_confidence", 0)
        sig_market = self._fusion_oracles["market"].evaluate(regime, regime_conf, qstate=self.qstate)

        sig_streak = self._fusion_oracles["streak"].evaluate(
            self.consecutive_losses, self.consecutive_wins, len(self.crash_history)
        )

        sig_qs = self._fusion_oracles["qs"].evaluate(self.qstate)

        best_target = self.last_market_analysis.get("best_target")
        if best_target is None:
            best_target = 1.5
        bayes_p = self.bayesian_win_probability(best_target)
        sig_bayes = self._fusion_oracles["bayes"].evaluate(bayes_p, best_target)

        sig_dist = self._fusion_oracles["dist"].evaluate(self.last_chi2_report, self.last_streak_report)

        sig_high_mult = self._fusion_oracles["high_mult"].evaluate(self.last_high_mult_stats, self.qstate)
        sig_tail = self._fusion_oracles["tail"].evaluate(self.last_chi2_report, self.last_ev_analysis)

        for sig in [
            sig_tick, sig_market, sig_streak, sig_qs, sig_bayes,
            sig_dist, sig_high_mult, sig_tail,
        ]:
            self.fusion.register_oracle(sig.name, sig)

        fusion_result = self.fusion.amplitude_fusion()
        self.last_fusion_result = fusion_result
        return fusion_result

    # --- Entry scoring ---

    def round_entry_score(self):
        """Score the current round for bet entry decision"""
        self.rounds_observed += 1
        if len(self.crash_history) < config.MIN_ROUNDS_FOR_BET:
            return 30, Action.OBSERVE

        # Run market analysis to get edges
        market_score, analysis = self.market_study_score()

        # Try MLP when ready
        if self.mlp.ready:
            features = extract_features(
                crash_history=self.crash_history,
                tick_deltas=self.tick_deltas,
                regime=analysis.get("regime", "neutral"),
                regime_conf=analysis.get("regime_confidence", 0),
                qs_conf=self.qstate.confidence(),
                qs_momentum=self.qstate.market_momentum(),
                qs_coherence=self.qstate.coherence(),
                consecutive_wins=self.consecutive_wins,
                consecutive_losses=self.consecutive_losses,
                balance_ratio=self._last_balance_ratio,
            )
            self._mlp_features = features
            mlp_result = self.mlp.predict(features)
            if mlp_result is not None:
                mlp_p_win, mlp_edges = mlp_result
                analysis["edges"] = mlp_edges
                analysis["mlp_active"] = True
                analysis["mlp_p_win"] = mlp_p_win

        edges = analysis.get("edges", {})

        # ---- Select best target from available edges ----
        if edges:
            # Filter out targets below minimum cashout multiplier
            valid_targets = [t for t in edges if t > config.MIN_CASHOUT_TARGET]
            if valid_targets:
                best_target = max(valid_targets, key=lambda t: edges[t])
                best_edge = edges[best_target]
            else:
                best_target = 1.5
                best_edge = 0.0
        else:
            best_target = 1.5
            best_edge = 0.0

        analysis["best_target"] = best_target
        analysis["best_edge"] = best_edge

        # Pre-compute fusion for diagnostics only
        if not analysis.get("mlp_active") and edges:
            fusion_result = self.run_fusion()
        else:
            fusion_result = {"signal": "BET", "confidence": abs(best_edge)}

        # --- Diagnostic logging ---
        sorted_edges = sorted(edges.items(), key=lambda x: x[1], reverse=True) if edges else []
        mlp_tag = "MLP" if analysis.get("mlp_active") else "EMP"
        print(f"[PRED] best_edge={best_edge:.4f} best_target={best_target} "
              f"top3={[(t, round(e,4)) for t,e in sorted_edges[:3]]} "
              f"n_targets={len(edges)} samples={analysis.get('samples',0)} {mlp_tag}")

        self.last_market_analysis = analysis
        if analysis.get("mlp_active"):
            self.last_market_analysis["fusion"] = fusion_result
        else:
            self.last_market_analysis["fusion"] = fusion_result
        self.last_market_analysis["qstate"] = self.qstate.state_dict()

        score = int(max(0, min(100, best_edge * 500 + 50)))
        return score, Action.BET

    def record_mlp_round(self, crash_point: float, consecutive_wins: int = 0,
                         consecutive_losses: int = 0, balance_ratio: float = 1.0):
        """Record round outcome for MLP training. Builds features from current state."""
        analysis = self.last_market_analysis or {}
        features = extract_features(
            crash_history=self.crash_history,
            tick_deltas=self.tick_deltas,
            regime=analysis.get("regime", "neutral"),
            regime_conf=analysis.get("regime_confidence", 0),
            qs_conf=self.qstate.confidence(),
            qs_momentum=self.qstate.market_momentum(),
            qs_coherence=self.qstate.coherence(),
            consecutive_wins=consecutive_wins,
            consecutive_losses=consecutive_losses,
            balance_ratio=balance_ratio,
        )
        self.mlp.record_round(features, crash_point)

    # --- Recommendations ---

    def get_recommendation(self) -> str:
        score, action = self.round_entry_score()
        analysis = self.last_market_analysis or {}
        regime = analysis.get("regime", "?")
        bs = analysis.get("best_target", 1.5)
        p_win = self.exact_win_probability(bs)

        if action == Action.BET:
            return (
                f"BET (sc={score}) | {regime}"
                f" | @ {bs}x (P={p_win:.1%})"
            )
        elif action == Action.OBSERVE:
            return f"OBSERVE (sc={score}) | {regime}"
        elif action == Action.SKIP:
            return f"SKIP (sc={score}) | {regime}"
        return "IDLE"

    # --- Advanced predictions ---

    def predict_crash_point(self, percentile: float = 0.5) -> dict:
        """Predict crash point distribution using multiple models"""
        ev_analysis = self.dist_analyzer.extreme_value_analysis()
        qstate_prob = self.qstate.probabilities()
        return {
            "evt_return_level_100": ev_analysis.get("return_level_100", 0.0),
            "evt_prob_exceed_10x": ev_analysis.get("prob_exceed_10x", 0.0),
            "evt_shape": ev_analysis.get("shape_parameter", 0.0),
            "regime": qstate_prob,
            "high_mult_stats": self.last_high_mult_stats,
            "confidence": self.qstate.confidence(),
        }
