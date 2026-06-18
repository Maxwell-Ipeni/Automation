import math
import statistics
from collections import deque

import config


class RiskParityManager:
    def __init__(self):
        self.history = deque(maxlen=500)
        self.window_sizes = [10, 30, 100]

    def record_result(self, profit: float, balance: float):
        self.history.append({
            "profit": profit,
            "balance": balance,
            "cumulative": balance,
        })

    def _compute_var(self, returns: list, alpha: float = 0.05) -> float:
        if len(returns) < 5:
            return 0.0
        sorted_ret = sorted(returns)
        idx = max(0, int(len(sorted_ret) * alpha))
        return abs(sorted_ret[idx])

    def _compute_cvar(self, returns: list, alpha: float = 0.05) -> float:
        if len(returns) < 5:
            return 0.0
        sorted_ret = sorted(returns)
        idx = max(0, int(len(sorted_ret) * alpha))
        tail = sorted_ret[:idx]
        return abs(sum(tail) / len(tail)) if tail else 0.0

    def _compute_drawdown(self) -> float:
        data = list(self.history)
        if not data:
            return 0.0
        peak = data[0]["cumulative"]
        max_dd = 0.0
        for d in data:
            peak = max(peak, d["cumulative"])
            dd = (peak - d["cumulative"]) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def risk_budget(self) -> dict:
        data = list(self.history)
        if len(data) < 5:
            return {"var": 0.05, "cvar": 0.08, "drawdown": 0.0,
                    "budget": config.BET_PERCENT}

        budgets = []
        for w in self.window_sizes:
            window = data[-w:] if len(data) >= w else data
            returns = [d["profit"] for d in window if d["profit"] != 0]
            if returns:
                var = self._compute_var(returns)
                cvar = self._compute_cvar(returns)
                vol = statistics.stdev(returns) if len(returns) > 1 else 0.05
                risk_budget = config.BET_PERCENT / max(var * 10, vol * 5, 0.01)
                budgets.append(risk_budget)

        dd = self._compute_drawdown()
        dd_penalty = math.exp(-3.0 * dd) if dd > 0 else 1.0
        budget = min(budgets) * dd_penalty if budgets else config.BET_PERCENT
        budget = max(config.BET_PERCENT * 0.1, min(config.MAX_BET_PERCENT, budget))

        return {
            "var": round(self._compute_var(
                [d["profit"] for d in data[-20:] if d["profit"] != 0]
            ), 4) if len(data) >= 5 else 0.05,
            "cvar": round(self._compute_cvar(
                [d["profit"] for d in data[-20:] if d["profit"] != 0]
            ), 4) if len(data) >= 5 else 0.08,
            "drawdown": round(dd, 4),
            "budget": round(budget, 4),
        }


class StreakAnalyzer:
    def __init__(self, window: int = 20):
        self.window = window
        self.results = deque(maxlen=window)

    def add(self, win: bool):
        self.results.append(win)

    def win_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(self.results) / len(self.results)

    def loss_run_length(self) -> int:
        run = 0
        for r in reversed(self.results):
            if not r:
                run += 1
            else:
                break
        return run

    def win_run_length(self) -> int:
        run = 0
        for r in reversed(self.results):
            if r:
                run += 1
            else:
                break
        return run

    def hot_streak(self) -> bool:
        return self.win_run_length() >= 3 and self.win_rate() > 0.65

    def cold_streak(self) -> bool:
        return self.loss_run_length() >= 3 and self.win_rate() < 0.35

    def mean_reversion_signal(self) -> float:
        wr = self.win_rate()
        if not self.results or len(self.results) < 5:
            return 0.0
        theoretical = 0.7
        gap = theoretical - wr
        return gap * 0.5
