import time
import logging
import config

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Compound session manager — realistic variance exploitation.
    Targets +20% per session, then auto-withdraws & restarts with compounded balance:
    100 → 120 → 144 → 173 → 207 → 248 → 298 → ...
    """
    def __init__(self, initial_balance: float):
        self.base_capital = initial_balance
        self.compound_balance = initial_balance
        self.session_balance = initial_balance
        self.session_number = 0
        self.session_start_time = 0.0
        self.session_high = initial_balance
        self.session_bets = 0
        self.session_wins = 0
        self.session_losses = 0
        self.session_profit = 0.0
        self.session_stopped = False
        self.session_stop_reason = ""
        self.total_sessions = 0
        self.total_profit = 0.0
        self.withdrawn_capital = 0.0
        self.history = []

        self.start_new_session()

    def start_new_session(self):
        self.session_number += 1
        self.session_balance = self.compound_balance
        self.session_start_time = time.time()
        self.session_high = self.compound_balance
        self.session_bets = 0
        self.session_wins = 0
        self.session_losses = 0
        self.session_profit = 0.0
        self.session_stopped = False
        self.session_stop_reason = ""
        self._log(f"SESSION {self.session_number} START — "
                  f"KES {self.compound_balance:.2f}")

    def update(self, current_balance: float, bet_won: bool = False, bet_amount: float = 0, profit: float = 0):
        if self.session_stopped:
            return

        self.session_balance = current_balance
        self.session_high = max(self.session_high, current_balance)
        self.session_profit = current_balance - self.compound_balance

        if bet_amount > 0:
            self.session_bets += 1
            if bet_won:
                self.session_wins += 1
            else:
                self.session_losses += 1

    def check_session_limits(self, current_balance: float) -> tuple:
        return False, ""

    def is_profit_target_stop(self) -> bool:
        return self.session_stopped and self.session_stop_reason.startswith("PROFIT_TARGET")

    def finish_session(self):
        elapsed = (time.time() - self.session_start_time) / 60
        pnl = self.session_balance - self.compound_balance
        profit_pct = pnl / self.compound_balance if self.compound_balance > 0 else 0

        self.total_sessions += 1
        self.total_profit += pnl

        total_bets = self.session_wins + self.session_losses
        win_rate = (self.session_wins / total_bets * 100) if total_bets > 0 else 0

        session_record = {
            "session": self.session_number,
            "start_balance": self.compound_balance,
            "end_balance": self.session_balance,
            "pnl": pnl,
            "pnl_pct": profit_pct,
            "bets": total_bets,
            "wins": self.session_wins,
            "losses": self.session_losses,
            "win_rate": round(win_rate, 1),
            "duration_m": round(elapsed, 1),
            "reason": self.session_stop_reason,
        }
        self.history.append(session_record)

        if profit_pct >= 0.20 - 0.001:
            self.compound_balance = self.session_balance
            self._log(f"SESSION {self.session_number} END ✓ — "
                      f"KES {self.compound_balance:.2f} (+{profit_pct:.1%}) | "
                      f"{elapsed:.1f}m | {self.session_wins}W/{self.session_losses}L | "
                      f"compound → KES {self.compound_balance:.2f}")
        else:
            prev_compound = self.compound_balance
            self.compound_balance = self.session_balance
            self._log(f"SESSION {self.session_number} END ✗ — "
                      f"KES {self.compound_balance:.2f} ({profit_pct:+.1%}) | "
                      f"{elapsed:.1f}m | {self.session_wins}W/{self.session_losses}L")

        if self.total_sessions >= config.COMPOUND_WITHDRAW_AFTER_SESSIONS:
            withdrawn = self.compound_balance - self.base_capital
            if withdrawn > 0:
                self.withdrawn_capital += withdrawn
                self.compound_balance = self.base_capital
                self._log(f"WITHDRAW: original capital KES {self.base_capital:.2f} secured, "
                          f"KES {withdrawn:.2f} profit withdrawn")

        self.start_new_session()
        return session_record

    def get_session_status(self) -> dict:
        elapsed = (time.time() - self.session_start_time) / 60
        profit_pct = ((self.session_balance - self.compound_balance) / self.compound_balance
                      * 100) if self.compound_balance > 0 else 0
        dd_pct = ((self.session_high - self.session_balance) / self.session_high
                  * 100) if self.session_high > 0 else 0
        return {
            "session": self.session_number,
            "compound_balance": self.compound_balance,
            "current_balance": self.session_balance,
            "profit_pct": round(profit_pct, 2),
            "drawdown_pct": round(dd_pct, 2),
            "elapsed_m": round(elapsed, 1),
            "bets": self.session_bets,
            "wins": self.session_wins,
            "losses": self.session_losses,
            "target_reached": profit_pct >= 20.0,
            "total_sessions": self.total_sessions,
            "total_profit": self.total_profit,
        }

    def _log(self, msg):
        logger.info("[SessionMgr] %s", msg)
        print(f"  {msg}", flush=True)