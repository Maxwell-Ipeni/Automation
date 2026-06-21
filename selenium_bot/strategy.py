import time
import logging
from collections import deque
from typing import Optional

import config
from predictor import CrashPredictor

logger = logging.getLogger(__name__)


class BetRecord:
    def __init__(self, round_id: int, amount: float, target: float,
                 outcome: str = None, profit: float = 0.0,
                 balance_after: float = 0.0):
        self.round_id = round_id
        self.amount = amount
        self.target = target
        self.outcome = outcome
        self.profit = profit
        self.balance_after = balance_after
        self.timestamp = time.time()


class Strategy:
    """Betting decision engine: prediction → Kelly sizing → risk checks."""

    def __init__(self, predictor: CrashPredictor, initial_balance: float):
        self.predictor = predictor
        self.balance = initial_balance
        self.session_start_balance = initial_balance
        self._global_peak = initial_balance
        self.history: deque = deque(maxlen=200)

        self.wins = 0
        self.losses = 0
        self.rounds_played = 0
        self.skipped = 0
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.active_bet: Optional[tuple] = None  # (round_id, amount, target, cashout)
        self.stopped = False

        self.session_id = 0
        self.session_start_time = time.time()
        self._last_prediction = {}

    # --- Kelly sizing ---

    def kelly_fraction(self, prob: float, target: float) -> float:
        """Full Kelly fraction: (p*b - q) / b."""
        if prob <= 0 or target <= 1.0:
            return 0.0
        b = target - 1.0
        q = 1.0 - prob
        return (prob * b - q) / b

    def compute_bet_amount(self, prob: float, target: float,
                           score: float = 50.0) -> float:
        """Return bet amount in KES, capped by bankroll and limits."""
        kelly = self.kelly_fraction(prob, target)

        if kelly <= 0:
            # No edge; use a small probe instead
            kelly = score / 10000.0

        # Apply fractional Kelly for safety
        frac = kelly * config.KELLY_FRACTION
        amount = self.balance * frac

        # Hard caps
        amount = max(config.MIN_BET, min(amount, config.MAX_BET,
                                         self.balance * config.MAX_BET_FRACTION))

        # Reduce on consecutive losses
        if self.consecutive_losses >= 2:
            amount *= 0.5
        if self.consecutive_losses >= 4:
            amount = config.MIN_BET

        return max(config.MIN_BET, min(amount, self.balance))

    # --- Entry decision ---

    def evaluate(self) -> tuple:
        """Return (action, amount, target). action is 'BET' or 'SKIP'."""
        if self.balance < config.MIN_BET:
            return "SKIP", 0, 0

        # After 2+ consecutive losses: force conservative targets only (≤2.0x)
        if self.consecutive_losses >= 2:
            self._safe_mode = True
        else:
            self._safe_mode = False

        pred = self.predictor.predict(consecutive_losses=self.consecutive_losses)
        self._last_prediction = pred

        if not pred["ready"]:
            return "SKIP", 0, 0

        ev = pred.get("ev", 0.0)
        target = pred["target"]
        prob = pred["prob"]

        # Hard stop: never bet if EV is negative or zero
        if ev <= 0:
            self.skipped += 1
            return "SKIP", 0, 0

        # Hard stop: minimum 2% EV edge required
        if ev < 0.02:
            self.skipped += 1
            return "SKIP", 0, 0

        # Root fix: block if quant model is worse than theoretical probability
        # Must run BEFORE safe_mode cap so we can block 3.0x at qp < theo even
        # when in safe mode (safe_mode would cap to 2.0x instead of blocking)
        quant_prob = pred.get("quant_prob", 0)
        theoretical_prob = pred.get("theoretical_prob", 0)
        if theoretical_prob > 0 and quant_prob < theoretical_prob:
            self.skipped += 1
            return "SKIP", 0, 0

        # Hard stop: in safe mode, only targets ≤ 2.0x
        if getattr(self, "_safe_mode", False) and target > 2.0:
            self.skipped += 1
            return "SKIP", 0, 0

        # Require minimum model confidence and updates before betting
        model_conf = pred.get("model_confidence", 0)
        min_updates = pred.get("model_updates", 0)
        if model_conf < 0.15 or min_updates < 20:
            self.skipped += 1
            return "SKIP", 0, 0

        # Extra guard: 3.0x bets need well-calibrated quant model (up ≥ 30)
        # and quant_prob significantly above theoretical (not just marginally)
        if target >= 2.9 and min_updates < 30:
            self.skipped += 1
            return "SKIP", 0, 0

        # Cap target at 3.0x to avoid degenerate long-shots
        target = min(target, 3.0)

        # Block 5.0x bets when quant probability is too low (qp < 30% = nearly theoretical loss)
        if target >= 5.0 and quant_prob < 0.30:
            self.skipped += 1
            return "SKIP", 0, 0

        conf_factor = min(1.0, model_conf / 2.0) if model_conf > 0 else 0.5
        score = max(0, ev * 500 + 50) * conf_factor

        amount = self.compute_bet_amount(prob, target, score=score)
        self._last_prediction = pred
        return "BET", amount, target

    # --- Outcome recording ---

    def record_win(self, round_id: int, amount: float, target: float,
                   actual_crash: float, profit: float):
        self.balance += profit
        self.wins += 1
        self.consecutive_wins += 1
        self.consecutive_losses = 0
        self.rounds_played += 1
        if self.balance > self._global_peak:
            self._global_peak = self.balance
        self.history.append(BetRecord(round_id, amount, target, "win", profit, self.balance))
        self.predictor.record_all_targets(actual_crash)
        logger.info("WIN: R%d KES %d @ %.2fx → %.2fx (profit: KES %+.2f, bal: KES %.2f)",
                    round_id, int(amount), target, actual_crash, profit, self.balance)

    def record_loss(self, round_id: int, amount: float, target: float,
                    actual_crash: float):
        loss = -amount
        self.balance += loss
        self.losses += 1
        self.consecutive_losses += 1
        self.consecutive_wins = 0
        self.rounds_played += 1
        if self.balance > self._global_peak:
            self._global_peak = self.balance
        self.history.append(BetRecord(round_id, amount, target, "loss", loss, self.balance))
        self.predictor.record_all_targets(actual_crash)
        logger.info("LOSS: R%d KES %d @ %.2fx → %.2fx (bal: KES %.2f)",
                    round_id, int(amount), target, actual_crash, self.balance)

    # --- Session ---

    def start_session(self) -> int:
        self.session_start_balance = self.balance
        self.session_start_time = time.time()
        self.wins = 0
        self.losses = 0
        self.rounds_played = 0
        self.skipped = 0
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.stopped = False

    def check_session_limits(self) -> Optional[str]:
        elapsed = (time.time() - self.session_start_time) / 60
        loss_from_peak = self._global_peak - self.balance
        loss_pct = loss_from_peak / self._global_peak if self._global_peak > 0 else 0

        # Profit target: 20% gain from session start AND enough rounds
        if self.balance >= self.session_start_balance * 1.20 and self.rounds_played >= config.SESSION_MIN_BETS:
            return f"PROFIT_TARGET: +{(self.balance / self.session_start_balance - 1) * 100:.0f}%"
        # Stop loss: drawdown from GLOBAL peak ≥ 15% AND 2+ consecutive losses
        # (requires real consecutive losses, not just 1 bet)
        if loss_pct >= config.SESSION_STOP_LOSS and self.consecutive_losses >= 2:
            return f"STOP_LOSS: -{loss_pct * 100:.1f}% (KES {loss_from_peak:.0f} down from peak)"
        if elapsed > config.SESSION_MAX_DURATION_MIN:
            return f"TIME_LIMIT: {elapsed:.0f}m"
        return None

    def get_stats(self) -> dict:
        total = self.wins + self.losses
        profit = self.balance - self.session_start_balance
        profit_pct = profit / self.session_start_balance if self.session_start_balance > 0 else 0
        return {
            "balance": round(self.balance, 2),
            "rounds": self.rounds_played,
            "wins": self.wins,
            "losses": self.losses,
            "skipped": self.skipped,
            "win_rate": round(self.wins / total * 100, 1) if total > 0 else 0,
            "profit": round(profit, 2),
            "profit_pct": round(profit_pct * 100, 1),
            "consecutive_wins": self.consecutive_wins,
            "consecutive_losses": self.consecutive_losses,
        }
