import math
import config
import hash_utils


class QuantumKellySizer:
    def __init__(self):
        self.current_drawdown = 0.0
        self.peak_balance = 0.0

    def update_peak(self, balance: float):
        self.peak_balance = max(self.peak_balance, balance)
        if self.peak_balance > 0:
            self.current_drawdown = (self.peak_balance - balance) / self.peak_balance

    def optimal_fraction(self, target: float, market_confidence: float,
                         regime_bias: float, momentum: float,
                         coherence: float, consecutive_losses: int,
                         consecutive_wins: int) -> float:
        p_base = hash_utils.theoretical_win_probability(target)
        q_base = 1.0 - p_base
        b = target - 1.0
        kelly = (p_base * b - q_base) / b if b > 0 else 0.0

        coh_boost = max(0, coherence - 0.3) * 0.5
        confidence_scalar = 1.0 + coh_boost

        regime_mult = 1.0 + regime_bias * 0.3
        momentum_adj = 1.0 + momentum * 0.2

        effective_kelly = max(0.0, kelly + coherence * 0.02)
        fraction = effective_kelly * regime_mult * momentum_adj * confidence_scalar
        fraction = max(0.0, min(config.MAX_BET_PERCENT, fraction))

        return fraction

    def compute_bet(self, balance: float, target: float,
                    market_confidence: float, regime_bias: float,
                    momentum: float, coherence: float,
                    consecutive_losses: int, consecutive_wins: int) -> tuple:
        self.update_peak(balance)
        fraction = self.optimal_fraction(
            target, market_confidence, regime_bias, momentum,
            coherence, consecutive_losses, consecutive_wins
        )
        amount = max(config.MIN_BET, min(balance * fraction, config.MAX_BET))
        return amount, fraction


class KellyDistribution:
    def __init__(self, target: float, n_samples: int = 100):
        self.target = target
        self.p_base = hash_utils.theoretical_win_probability(target)
        self.q_base = 1.0 - self.p_base
        self.b = target - 1.0
        self.n_samples = n_samples

    def sample_kelly(self) -> list:
        import random
        samples = []
        for _ in range(self.n_samples):
            p_sample = self.p_base + random.uniform(-0.05, 0.05)
            p_sample = max(0.01, min(0.99, p_sample))
            if self.b > 0:
                f = (p_sample * self.b - (1 - p_sample)) / self.b
                samples.append(max(0.0, f))
            else:
                samples.append(0.0)
        return samples

    def expected_fraction(self) -> float:
        samples = self.sample_kelly()
        return sum(samples) / len(samples) if samples else 0.0

    def confidence_interval(self, alpha: float = 0.05) -> tuple:
        samples = sorted(self.sample_kelly())
        n = len(samples)
        lower_idx = max(0, int(n * alpha / 2))
        upper_idx = min(n - 1, int(n * (1 - alpha / 2)))
        return samples[lower_idx], samples[upper_idx]
