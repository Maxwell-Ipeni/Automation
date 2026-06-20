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
                         consecutive_wins: int,
                         predicted_prob: float = None) -> float:
        if predicted_prob is not None:
            q = 1.0 - predicted_prob
            b = (1.0 - config.HOUSE_EDGE) * target - 1.0
            kelly = (predicted_prob * b - q) / b if b > 0 else 0.0
        else:
            kelly = hash_utils.kelly_fraction(target)
        return max(0.0, kelly)

    def compute_bet(self, balance: float, target: float,
                    market_confidence: float, regime_bias: float,
                    momentum: float, coherence: float,
                    consecutive_losses: int, consecutive_wins: int,
                    predicted_prob: float = None) -> tuple:
        self.update_peak(balance)
        fraction = self.optimal_fraction(
            target, market_confidence, regime_bias, momentum,
            coherence, consecutive_losses, consecutive_wins,
            predicted_prob=predicted_prob,
        )
        amount = max(0, balance * fraction)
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
