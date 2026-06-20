from collections import deque
import time
import threading

import config
import hash_utils
from predictor import Predictor
from game_types import Action
from bet_sizing import QuantumKellySizer
from risk_parity import RiskParityManager, StreakAnalyzer
from auto_tuner import AutoTuner
from thompson_sampler import ThompsonTargetSampler, TARGET_GRID
from distribution_analyzer import CalibrationMonitor
from online_lr import OnlineLR
from session_manager import SessionManager
from trend_analyzer import TrendAnalyzer
from adaptive_target import AdaptiveTarget
from crash_queue import CrashUpdateQueue


class BetRecord:
    def __init__(self, round_id, amount, target, outcome=None, profit=0.0):
        self.round_id = round_id
        self.amount = amount
        self.target = target
        self.outcome = outcome
        self.profit = profit
        self.timestamp = time.time()


class Strategy:
    def __init__(self, predictor: Predictor, initial_balance: float,
                 training_only: bool = False, crash_queue: CrashUpdateQueue = None):
        self.predictor = predictor
        self.balance = initial_balance
        self.start_balance = initial_balance
        self.session_start_balance = initial_balance
        self.history = deque(maxlen=200)
        self.rounds_played = 0
        self.wins = 0
        self.losses = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.skipped_rounds = 0
        self.active_bet = None
        self.stopped = False
        self.cool_down_remaining = 0
        self.current_drawdown = 0.0
        self._last_target = 1.5
        self.training_only = training_only
        self._lock = threading.Lock()

        self.kelly_sizer = QuantumKellySizer()
        self.risk_parity = RiskParityManager()
        self.streak_analyzer = StreakAnalyzer(window=20)
        self.auto_tuner = AutoTuner()
        self.thompson_sampler = ThompsonTargetSampler(targets=TARGET_GRID)
        self.online_lr = OnlineLR(targets=TARGET_GRID, min_samples=40)
        self.session_manager = SessionManager(initial_balance)
        self.calibration_monitor = CalibrationMonitor(window=100)
        self._pending_prediction: dict = {}

        # Thread-safe crash queue for background model training
        self.crash_queue = crash_queue or CrashUpdateQueue()
        self.adaptive_target = AdaptiveTarget(window=50, quant_lr=0.005)

    def _feed_preloaded_history(self, crashes):
        """Feed historical crashes into adaptive_target at startup (study phase)."""
        for c in crashes:
            self.adaptive_target.add_crash(c)

    def kelly_bet_fraction(self, target: float) -> float:
        return max(0, self.predictor.kelly_fraction(target))

    def should_stop(self) -> bool:
        if self.stopped:
            return True
        return False

    def _compute_adaptive_target_ceiling(self, regime, regime_conf, coherence, momentum):
        if not config.ADAPTIVE_TARGET_ENABLED:
            return config.MAX_TARGET_NORMAL

        if regime == "bullish" and regime_conf > config.REGIME_HIGH_MULTIPLIER_THRESHOLD and coherence > config.COHERENCE_HIGH_MULTIPLIER_THRESHOLD:
            if momentum > config.MOMENTUM_HIGH_MULTIPLIER_BOOST:
                return 20.0
            return config.MAX_TARGET_BULLISH

        if regime == "neutral" and coherence > 0.6:
            return 5.0

        if regime == "volatile":
            return 2.0

        return config.MAX_TARGET_NORMAL

    def evaluate(self):
        score, action = self.predictor.round_entry_score()
        if self.training_only:
            analysis = self.predictor.last_market_analysis or {}
            bt = analysis.get("best_target")
            rec = analysis.get("recommended_target")
            self._last_target = bt if bt else (rec if rec else self._last_target)
            return Action.OBSERVE, 0, 0, 0
        if action in (Action.SKIP, Action.OBSERVE):
            self.skipped_rounds += 1
            analysis = self.predictor.last_market_analysis or {}
            bt = analysis.get("best_target")
            rec = analysis.get("recommended_target")
            self._last_target = bt if bt else (rec if rec else self._last_target)
            return action, 0, 0, 0

        analysis = self.predictor.last_market_analysis or {}
        mlp_active = analysis.get("mlp_active", False)

        qstate_dict = analysis.get("qstate", {})
        regime = analysis.get("regime", "neutral")
        regime_conf = analysis.get("regime_confidence", 0)
        coherence = qstate_dict.get("coherence", 0)
        momentum = qstate_dict.get("momentum", 0)
        target_ceiling = self._compute_adaptive_target_ceiling(
            regime, regime_conf, coherence, momentum,
        )

        # Use blended adaptive_target — updated concurrently by background thread
        target, p_predicted, target_info = self.adaptive_target.get_target()
        target = min(target, target_ceiling)
        target = max(config.MIN_CASHOUT_TARGET, target)
        self._last_target = target
        self._last_prediction = target_info

        cashout_target = target
        p_predicted = max(0.01, min(0.99, p_predicted))

        bet_amount, kelly_frac = self.kelly_sizer.compute_bet(
            self.balance, target,
            1.0, 0, 0, 0,
            self.consecutive_losses, self.consecutive_wins,
            predicted_prob=p_predicted,
        )

        if bet_amount <= 0:
            probe_frac = score / 10000.0
            bet_amount = max(0, self.balance * probe_frac)

        if self.balance < config.MIN_BET_AMOUNT:
            self.skipped_rounds += 1
            return Action.OBSERVE, 0, target, cashout_target
        bet_amount = max(config.MIN_BET_AMOUNT, min(bet_amount, config.MAX_BET_AMOUNT, self.balance))

        self._pending_prediction[target] = self.predictor.exact_win_probability(target)
        return Action.BET, bet_amount, target, cashout_target

    def _record_result(self, won: bool, round_id: int, bet_amount: float,
                       target: float, actual_crash: float):
        """Internal shared result recording — called by both record_win/record_loss."""
        with self._lock:
            self.rounds_played += 1
            self.history.append(BetRecord(round_id, bet_amount, target,
                                          "win" if won else "loss",
                                          bet_amount * (target - 1) if won else -bet_amount))

            self.risk_parity.record_result(
                bet_amount * (target - 1) if won else -bet_amount,
                self.balance
            )
            self.streak_analyzer.add(won)
            self.auto_tuner.record_round(won, target, actual_crash, self.balance,
                                         100 if won else 0)

            grid_target = min(TARGET_GRID, key=lambda t: abs(t - target))
            self.thompson_sampler.update(grid_target, won)

            qstate = self.predictor.qstate.state_dict()
            balance_ratio = (self.balance / self.session_manager.compound_balance
                            if self.session_manager.compound_balance > 0 else 1.0)

            if actual_crash is not None:
                self.predictor.add_crash(actual_crash)
                self.predictor.record_mlp_round(
                    crash_point=actual_crash,
                    consecutive_wins=self.consecutive_wins,
                    consecutive_losses=self.consecutive_losses,
                    balance_ratio=balance_ratio,
                )
                # Push to background training queue — NON-BLOCKING
                self.crash_queue.push(actual_crash)

            self.online_lr.record_round(
                target=grid_target, won=won,
                crash_history=list(self.predictor.crash_history),
                tick_deltas=list(self.predictor.tick_deltas),
                regime=self.predictor.last_market_analysis.get("regime", "neutral"),
                regime_conf=self.predictor.last_market_analysis.get("regime_confidence", 0.0),
                qs_conf=qstate.get("confidence", 0.0),
                qs_momentum=qstate.get("momentum", 0.0),
                qs_coherence=qstate.get("coherence", 0.0),
                consecutive_wins=self.consecutive_wins if won else 0,
                consecutive_losses=0 if won else self.consecutive_losses,
                balance_ratio=balance_ratio,
            )

            self._update_drawdown()
            self._update_cooldown()
            self._record_oracle_accuracy(won)

            pred_prob = self._pending_prediction.pop(target, None)
            if pred_prob is not None:
                self.calibration_monitor.record(target, pred_prob, won)

    def record_win(self, round_id: int, bet_amount: float,
                   target: float, actual_crash: float = None):
        profit = bet_amount * (target - 1)
        self.balance += profit
        self.wins += 1
        self.consecutive_wins += 1
        self.consecutive_losses = 0
        self.predictor.consecutive_losses = 0
        self.predictor.total_wins += 1
        self.session_manager.update(self.balance, True, bet_amount, profit)
        self._record_result(True, round_id, bet_amount, target, actual_crash)

    def record_loss(self, round_id: int, bet_amount: float,
                    target: float, actual_crash: float = None):
        loss = -bet_amount
        self.balance += loss
        self.losses += 1
        self.consecutive_losses += 1
        self.consecutive_wins = 0
        self.predictor.consecutive_losses = self.consecutive_losses
        self.predictor.total_losses += 1
        self.session_manager.update(self.balance, False, bet_amount, loss)
        self._record_result(False, round_id, bet_amount, target, actual_crash)

    def _update_drawdown(self):
        peak = max(self.start_balance, self.balance)
        self.current_drawdown = max(0, peak - self.balance) / peak if peak > 0 else 0

    def _update_cooldown(self):
        self.cool_down_remaining = 0

    def get_stats(self) -> dict:
        total = self.wins + self.losses
        return {
            "balance": self.balance,
            "rounds_played": self.rounds_played,
            "wins": self.wins,
            "losses": self.losses,
            "skipped": self.skipped_rounds,
            "win_rate": (self.wins / total * 100) if total > 0 else 0,
            "profit": self.balance - self.start_balance,
            "session_profit": self.balance - self.session_start_balance,
            "consecutive_losses": self.consecutive_losses,
            "consecutive_wins": self.consecutive_wins,
            "cool_down": self.cool_down_remaining,
            "target": self._last_target,
            "drawdown": round(self.current_drawdown, 4),
        }

    def run_auto_tune(self) -> dict:
        return self.auto_tuner.evaluate({})

    def reset_for_new_session(self):
        self.session_start_balance = self.balance
        self.wins = 0
        self.losses = 0
        self.rounds_played = 0
        self.skipped_rounds = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.cool_down_remaining = 0
        self.current_drawdown = 0.0
        self.stopped = False
        self.active_bet = None

    def is_session_complete(self) -> bool:
        return self.stopped

    def get_session_summary(self) -> dict:
        sm = self.session_manager
        sm.session_balance = self.balance
        elapsed = (time.time() - sm.session_start_time) / 60
        profit_pct = ((self.balance - sm.compound_balance) / sm.compound_balance
                      * 100) if sm.compound_balance > 0 else 0
        return {
            "session": sm.session_number,
            "compound_balance": sm.compound_balance,
            "end_balance": self.balance,
            "profit_pct": round(profit_pct, 2),
            "wins": self.wins,
            "losses": self.losses,
            "duration_m": round(elapsed, 1),
            "total_sessions": sm.total_sessions,
            "total_profit": sm.total_profit,
            "withdrawn": sm.withdrawn_capital,
            "history": sm.history,
        }

    def _record_oracle_accuracy(self, won: bool):
        try:
            fusion_result = getattr(self.predictor, 'last_fusion_result', None)
            if not fusion_result or 'oracles' not in fusion_result:
                return
            for oracle in fusion_result['oracles']:
                name = oracle.get('name', '')
                signal = oracle.get('signal', '')
                if signal == 'BET':
                    correct = won
                elif signal == 'SKIP':
                    correct = not won
                else:
                    correct = None
                if correct is not None:
                    self.predictor.fusion.record_oracle_outcome(name, correct)
        except Exception:
            pass
