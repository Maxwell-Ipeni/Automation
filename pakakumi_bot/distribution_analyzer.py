import math
import config
import hash_utils


class DistributionAnalyzer:
    def __init__(self):
        self.crash_history = []
        self.bins = {}

    def add_crash(self, multiplier: float):
        self.crash_history.append(multiplier)
        if len(self.crash_history) > config.HISTORY_SIZE:
            self.crash_history.pop(0)

    def _expected_count(self, lower: float, upper: float, total: int) -> float:
        p_lower = hash_utils.theoretical_win_probability(upper)
        p_upper = hash_utils.theoretical_win_probability(lower)
        p_in_range = p_lower - p_upper
        return p_in_range * total

    def chi_squared_test(self, bins: list = None) -> dict:
        if bins is None:
            bins = [(1.0, 1.1), (1.1, 1.5), (1.5, 2.0), (2.0, 3.0),
                    (3.0, 5.0), (5.0, 10.0), (10.0, float("inf"))]

        data = self.crash_history
        if len(data) < 10:
            return {"chi_squared": 0, "p_value": 1.0, "reject": False,
                    "message": "Insufficient data"}

        n = len(data)
        chi2 = 0.0
        bin_results = []

        for lower, upper in bins:
            observed = sum(1 for c in data if lower <= c < upper)
            expected = self._expected_count(lower, upper, n)
            t = 0.0
            if expected > 0:
                t = (observed - expected) ** 2 / expected
                chi2 += t
            bin_results.append({
                "range": f"{lower}-{upper}",
                "observed": observed,
                "expected": round(expected, 1),
                "term": round(t, 3),
            })

        df = len(bins) - 1
        p_value = self._chi2_p_value(chi2, df)
        reject = p_value < 0.05

        return {
            "chi_squared": round(chi2, 3),
            "dof": df,
            "p_value": round(p_value, 4),
            "reject": reject,
            "sample_size": n,
            "bins": bin_results,
            "message": "Distribution matches expected" if not reject
                       else "WARNING: Distribution deviates from expected!",
        }

    def _chi2_p_value(self, chi2: float, df: int) -> float:
        if df <= 0 or chi2 < 0:
            return 1.0
        return 1.0 - self._gamma_cdf(chi2 / 2, df / 2)

    def _gamma_cdf(self, x: float, a: float) -> float:
        if x <= 0 or a <= 0:
            return 0.0
        return self._regularized_gamma_p(a, x)

    def _regularized_gamma_p(self, a: float, x: float) -> float:
        if x < a + 1:
            return self._series_gamma(a, x)
        return 1.0 - self._continued_fraction_gamma(a, x)

    def _series_gamma(self, a: float, x: float) -> float:
        ap, total, del_ = a, 1.0 / a, 1.0 / a
        for _ in range(100):
            ap += 1
            del_ *= x / ap
            total += del_
            if abs(del_) < abs(total) * 1e-14:
                break
        return total * math.exp(-x + a * math.log(x) - self._log_gamma(a))

    def _continued_fraction_gamma(self, a: float, x: float) -> float:
        b = x + 1 - a
        c, d, h = 1.0 / 1e-30, 1.0 / 1e-30, 1.0 / 1e-30
        for i in range(100):
            n = i + 1
            b += 2
            d = b - n * (n - a) * (1.0 / d) if d != 0 else 1e-30
            c = b - n * (n - a) / c if c != 0 else 1e-30
            d = 1.0 / d
            delta = c * d
            h *= delta
            if abs(delta - 1) < 1e-14:
                break
        return h * math.exp(-x + a * math.log(x) - self._log_gamma(a))

    def _log_gamma(self, x: float) -> float:
        coeffs = [
            76.18009172947146, -86.50532032941677,
            24.01409824083091, -1.231739572450155,
            0.1208650973866179e-2, -0.5395239384953e-5,
        ]
        y = x
        tmp = x + 5.5
        tmp -= (x + 0.5) * math.log(tmp)
        ser = 1.000000000190015
        for c in coeffs:
            y += 1
            ser += c / y
        return -tmp + math.log(2.5066282746310005 * ser / x)

    def streak_analysis(self, target: float = None) -> dict:
        if target is None:
            target = config.CASHOUT_TARGET
        data = self.crash_history
        if not data:
            return {}
        p_loss = 1 - hash_utils.theoretical_win_probability(target)

        consecutive_losses = 0
        max_consecutive_losses = 0
        total_loss_streaks = 0

        for c in data:
            if c < target:
                consecutive_losses += 1
            else:
                if consecutive_losses > 0:
                    total_loss_streaks += 1
                max_consecutive_losses = max(
                    max_consecutive_losses, consecutive_losses
                )
                consecutive_losses = 0
        if consecutive_losses > 0:
            total_loss_streaks += 1
            max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)

        n = len(data)
        worst_expected = hash_utils.expected_max_consecutive_losses(target, n)
        prob_worst = hash_utils.streak_probability(target, max_consecutive_losses)

        return {
            "p_win": round(1 - p_loss, 4),
            "p_loss": round(p_loss, 4),
            "max_consecutive_losses": max_consecutive_losses,
            "expected_max_losses": round(worst_expected, 1),
            "prob_of_worst_streak": prob_worst,
            "anomalous": prob_worst < 0.001,
        }
