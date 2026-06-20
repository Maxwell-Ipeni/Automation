import math
import random
import config


class QuantumAnnealingOptimizer:
    def __init__(self, historical_crashes: list[float] = None):
        self.data = historical_crashes or []
        self.best_params = {}
        self.best_score = float("-inf")
        self.history = []

        self.param_space = {
            "bet_pct": (0.005, 0.10, 0.005),
            "cashout_target": (1.20, 2.00, 0.01),
            "bet_threshold": (30, 90, 1),
            "cooldown_after_losses": (1, 6, 1),
            "stop_loss_pct": (0.10, 0.40, 0.01),
            "max_consecutive_skips": (2, 10, 1),
            "p1_tick_leak_ms": (2, 15, 1),
            "min_rounds_for_bet": (2, 10, 1),
        }

    def add_data(self, crashes: list[float]):
        self.data.extend(crashes)

    def _random_params(self) -> dict:
        params = {}
        for name, (lo, hi, step) in self.param_space.items():
            if step >= 1:
                params[name] = random.randint(int(lo), int(hi))
            else:
                n_steps = int((hi - lo) / step) + 1
                idx = random.randint(0, n_steps - 1)
                params[name] = round(lo + idx * step, 4)
        return params

    def _neighbor(self, params: dict, temperature: float) -> dict:
        new = dict(params)
        key = random.choice(list(self.param_space.keys()))
        lo, hi, step = self.param_space[key]
        scale = max(1, int(temperature * 5))
        if step >= 1:
            delta = random.randint(-scale, scale) * max(1, int(step))
            new[key] = max(int(lo), min(int(hi), new.get(key, lo) + delta))
        else:
            delta = random.uniform(-step * scale, step * scale)
            new[key] = round(max(lo, min(hi, new.get(key, lo) + delta)), 4)
        return new

    def _simulate(self, params: dict) -> float:
        if len(self.data) < 20:
            return 0.0
        balance = config.STARTING_BALANCE
        wins = 0
        losses = 0
        peak = balance
        max_drawdown = 0.0
        consec_losses = 0
        cool_down = 0
        skipped = 0
        target = params["cashout_target"]
        bet_pct = params["bet_pct"]
        threshold = params["bet_threshold"]
        min_rounds = params["min_rounds_for_bet"]

        for i, crash in enumerate(self.data):
            if cool_down > 0:
                cool_down -= 1
                skipped += 1
                continue
            if i < min_rounds:
                skipped += 1
                continue
            if crash >= 20.0:
                skipped += 1
                continue
            bet = max(config.MIN_BET, min(balance * bet_pct, config.MAX_BET))
            if balance < bet:
                break
            if crash >= target:
                balance += bet * (target - 1)
                wins += 1
                consec_losses = 0
            else:
                balance -= bet
                losses += 1
                consec_losses += 1
                if consec_losses >= params["cooldown_after_losses"]:
                    cool_down = min(
                        params["max_consecutive_skips"],
                        params["cooldown_after_losses"]
                        + (consec_losses - params["cooldown_after_losses"]) * 2,
                    )
            peak = max(peak, balance)
            dd = (peak - balance) / peak
            max_drawdown = max(max_drawdown, dd)
            if balance <= 0:
                break

        total = wins + losses
        if total == 0:
            return -9999
        win_rate = wins / total
        profit = balance - 1000
        sharpe = profit / max(max_drawdown, 0.001)
        score = win_rate * 50 + (profit / 1000) * 30 - max_drawdown * 20
        return score

    def optimize(self, iterations: int = 5000,
                 T_start: float = 10.0, T_end: float = 0.01):
        if not self.data:
            return {}
        current = self._random_params()
        current_score = self._simulate(current)
        self.best_params = dict(current)
        self.best_score = current_score
        self.history = []

        for i in range(iterations):
            t = T_start * (T_end / T_start) ** (i / max(iterations, 1))
            quantum_fluctuation = 1.0 + 0.3 * math.sin(i * 0.1)
            T_eff = t * quantum_fluctuation
            candidate = self._neighbor(current, T_eff)
            candidate_score = self._simulate(candidate)
            delta = candidate_score - current_score
            if delta > 0 or random.random() < math.exp(delta / max(T_eff, 0.001)):
                current = candidate
                current_score = candidate_score
                if current_score > self.best_score:
                    self.best_params = dict(current)
                    self.best_score = current_score
            self.history.append({
                "iteration": i,
                "temperature": round(t, 4),
                "score": round(current_score, 2),
                "best_score": round(self.best_score, 2),
                "quantum_fluctuation": round(quantum_fluctuation, 3),
            })

        return {
            "best_params": self.best_params,
            "best_score": round(self.best_score, 2),
            "iterations": iterations,
            "converged": len(self.history) > 100
            and abs(self.history[-50]["best_score"]
                    - self.history[-1]["best_score"]) < 0.1,
        }
