from collections import deque
import time

import config
import hash_utils
from predictor import Predictor, Action
from bet_sizing import QuantumKellySizer
from risk_parity import RiskParityManager, StreakAnalyzer
from auto_tuner import AutoTuner
from target_tiers import TargetTierManager


class BetRecord:
    def __init__(self, round_id, amount, target, outcome=None, profit=0.0):
        self.round_id = round_id
        self.amount = amount
        self.target = target
        self.outcome = outcome
        self.profit = profit
        self.timestamp = time.time()


class Strategy:
    def __init__(self, predictor: Predictor, initial_balance: float):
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

        self.kelly_sizer = QuantumKellySizer()
        self.risk_parity = RiskParityManager()
        self.streak_analyzer = StreakAnalyzer(window=20)
        self.auto_tuner = AutoTuner()
        self.tier_manager = TargetTierManager()

    def kelly_bet_fraction(self, target: float) -> float:
        kelly = self.predictor.kelly_fraction(target)
        if kelly <= 0:
            return config.BET_PERCENT
        return min(kelly, config.BET_PERCENT * 1.5)

    def should_stop(self) -> bool:
        if self.stopped:
            return True
        loss_pct = (self.session_start_balance - self.balance) / self.session_start_balance
        gain_pct = (self.balance - self.session_start_balance) / self.session_start_balance
        if loss_pct >= config.SESSION_STOP_LOSS_PCT:
            print(f"[STOP] Session stop-loss: {loss_pct:.1%}")
            self.stopped = True
            return True
        if gain_pct >= config.SESSION_PROFIT_TARGET_PCT:
            print(f"[STOP] Profit target: {gain_pct:.1%}")
            self.stopped = True
            return True
        if self.consecutive_losses >= 5:
            print(f"[STOP] 5 consecutive losses")
            self.stopped = True
            return True
        return False

    def evaluate(self):
        if self.cool_down_remaining > 0:
            self.cool_down_remaining -= 1
            self.skipped_rounds += 1
            return Action.SKIP, 0, 0
        score, action = self.predictor.round_entry_score()
        if action in (Action.SKIP, Action.OBSERVE):
            self.skipped_rounds += 1
            return action, 0, 0

        analysis = self.predictor.last_market_analysis or {}
        recommended_target = analysis.get("recommended_target", config.CASHOUT_TARGET)
        best_target = analysis.get("best_target", recommended_target)

        qstate = analysis.get("qstate", {})
        qs_conf = qstate.get("confidence", 0.0)
        regime_bias = qstate.get("regime_bias", 0.0)
        momentum = qstate.get("momentum", 0.0)
        coherence = qstate.get("coherence", 0.0)

        fusion_result = analysis.get("fusion", {})
        fusion_conf = fusion_result.get("confidence", 0)

        session_profit_pct = (self.balance - self.session_start_balance) / max(self.session_start_balance, 1)

        self.tier_manager.update_state(
            self.consecutive_losses, self.current_drawdown, session_profit_pct
        )
        selected_tier = self.tier_manager.select(score, fusion_conf, qs_conf)
        target = selected_tier["target"]

        market_confidence = (qs_conf * 0.5 + fusion_conf * 0.5)

        bet_amount, kelly_frac = self.kelly_sizer.compute_bet(
            self.balance, target,
            market_confidence, regime_bias, momentum, coherence,
            self.consecutive_losses, self.consecutive_wins,
        )

        budget_info = self.risk_parity.risk_budget()
        risk_budget = budget_info.get("budget", config.BET_PERCENT)
        bet_amount = min(bet_amount, self.balance * risk_budget)

        if self.consecutive_losses >= 2:
            bet_amount *= 0.5
        if self.consecutive_wins >= 3:
            bet_amount = min(bet_amount * 1.2, config.MAX_BET)

        if self.current_drawdown > config.DRAWDOWN_QUARTER_AT:
            bet_amount *= 0.25
        elif self.current_drawdown > config.DRAWDOWN_HALVE_AT:
            bet_amount *= 0.5

        bet_amount = max(config.MIN_BET, min(bet_amount, config.MAX_BET))

        return Action.BET, bet_amount, target

    def record_win(self, round_id, bet_amount, target, actual_crash):
        profit = bet_amount * (target - 1)
        self.balance += bet_amount * target
        self.wins += 1
        self.consecutive_wins += 1
        self.consecutive_losses = 0
        self.predictor.consecutive_losses = 0
        self.predictor.total_wins += 1
        self.tier_manager.on_win()
        self.history.append(BetRecord(round_id, bet_amount, target, "win", profit))
        self.rounds_played += 1
        self.risk_parity.record_result(profit, self.balance)
        self.streak_analyzer.add(True)
        self.auto_tuner.record_round(True, target, actual_crash, self.balance, 100)
        self._update_drawdown()
        self._update_cooldown()

    def record_loss(self, round_id, bet_amount, target):
        loss = -bet_amount
        self.balance -= bet_amount
        self.losses += 1
        self.consecutive_losses += 1
        self.consecutive_wins = 0
        self.predictor.consecutive_losses = self.consecutive_losses
        self.predictor.total_losses += 1
        self.tier_manager.on_loss()
        self.history.append(BetRecord(round_id, bet_amount, target, "loss", loss))
        self.rounds_played += 1
        self.risk_parity.record_result(loss, self.balance)
        self.streak_analyzer.add(False)
        self.auto_tuner.record_round(False, target, 0, self.balance, 0)
        self._update_drawdown()
        self._update_cooldown()

    def _update_drawdown(self):
        peak = max(self.start_balance, self.balance)
        self.current_drawdown = max(0, peak - self.balance) / peak if peak > 0 else 0

    def _update_cooldown(self):
        if self.consecutive_losses >= config.COOLDOWN_AFTER_LOSSES:
            extra = self.consecutive_losses - config.COOLDOWN_AFTER_LOSSES
            self.cool_down_remaining = config.COOLDOWN_AFTER_LOSSES + extra * config.COOLDOWN_MULTIPLIER
            self.cool_down_remaining = min(self.cool_down_remaining, config.MAX_CONSECUTIVE_SKIPS)
            if self.cool_down_remaining > 0:
                q = 1 - self.predictor.exact_win_probability()
                prob = q ** self.cool_down_remaining
                print(f"[COOLDOWN] {self.cool_down_remaining}r after {self.consecutive_losses}L "
                      f"(P({self.cool_down_remaining}L streak)={prob:.4f})")

    def get_profit_lock_active(self) -> bool:
        gain_pct = (self.balance - self.session_start_balance) / self.session_start_balance
        return gain_pct >= config.PROFIT_LOCK_THRESHOLD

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
            "tier": self.tier_manager.get_current_tier_name(),
            "target": self.tier_manager.get_current_target(),
            "drawdown": round(self.current_drawdown, 4),
        }

    def run_auto_tune(self) -> dict:
        result = self.auto_tuner.evaluate({})
        if result.get("adjust"):
            tier_idx = 1
            if self.tier_manager.current_idx > 0:
                delta = config.AUTO_TUNE_TIER_ADJUST_DELTA
                self.tier_manager.adjust_threshold(tier_idx, delta)
        return result
