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

        # After 3+ consecutive losses: force conservative targets only (≤3.0x)
        if self.consecutive_losses >= 3:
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

        # Cap target at 5.0x to avoid degenerate long-shots
        target = min(target, 5.0)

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
        profit_pct = ((self.balance - self.session_start_balance)
                      / self.session_start_balance)
        peak = max(self.session_start_balance, self.balance)
        dd = (peak - self.balance) / peak if peak > 0 else 0

        if (profit_pct >= config.SESSION_PROFIT_TARGET
                and self.rounds_played >= config.SESSION_MIN_BETS):
            return f"PROFIT_TARGET: +{profit_pct:.1%}"
        if dd >= config.SESSION_STOP_LOSS and self.rounds_played >= 1:
            return f"STOP_LOSS: -{dd:.1%}"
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
