import math
import os
from collections import deque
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
            target = 1.5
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

    def extreme_value_analysis(self, threshold: float = 10.0) -> dict:
        data = self.crash_history
        if len(data) < 20:
            return {
                "threshold": threshold,
                "n_exceedances": 0,
                "shape_parameter": 0.0,
                "scale_parameter": 0.0,
                "prob_exceed_10x": 0.0,
                "return_level_100": 0.0,
                "insufficient_data": True,
            }

        pot_data = [c for c in data if c >= threshold]
        n_exc = len(pot_data)
        n_total = len(data)

        if n_exc < 3:
            return {
                "threshold": threshold,
                "n_exceedances": n_exc,
                "shape_parameter": 0.0,
                "scale_parameter": 0.0,
                "prob_exceed_10x": n_exc / n_total,
                "return_level_100": 0.0,
                "insufficient_exceedances": True,
            }

        exc_mean = sum(pot_data) / n_exc
        exc_std_sq = sum((c - exc_mean) ** 2 for c in pot_data) / n_exc
        exc_std = math.sqrt(exc_std_sq) if exc_std_sq > 0 else 1.0

        u = threshold
        beta = 0.5 * exc_std
        xi = 0.1 * (exc_mean - u) / exc_std if exc_std > 0 else 0.0
        xi = max(-0.5, min(0.5, xi))

        prob_exceed_10 = n_exc / n_total
        if xi > 0.01:
            z = 1 + xi * (10.0 - u) / beta
            if z > 0:
                prob_exceed_10 = prob_exceed_10 * (z ** (-1.0 / xi))
            else:
                prob_exceed_10 = 0.0
        elif xi < -0.01:
            z = 1 + xi * (10.0 - u) / beta
            if z > 0:
                prob_exceed_10 = prob_exceed_10 * (z ** (-1.0 / xi))
            else:
                prob_exceed_10 = 1.0

        return_level_100 = threshold
        if xi > 0.01 and beta > 0:
            return_level_100 = u + (beta / xi) * (((100.0 * n_total / n_exc) ** xi) - 1)
            return_level_100 = max(threshold, return_level_100)

        return {
            "threshold": threshold,
            "n_exceedances": n_exc,
            "exceedance_rate": round(n_exc / n_total, 4),
            "shape_parameter": round(xi, 4),
            "scale_parameter": round(beta, 4),
            "prob_exceed_10x": round(prob_exceed_10, 4),
            "return_level_100": round(return_level_100, 2),
            "heavy_tail": xi > 0.1,
            "sample_size": n_total,
        }

    def save_state(self, db_path: str = "data/pakakumi_state.db") -> None:
        """Save distribution analyzer state to database."""
        from persistence import safe_write
        import json
        safe_write(
            db_path, "distribution_state",
            {
                "crash_history": json.dumps([float(c) for c in self.crash_history]),
                "bins": json.dumps({str(k): list(v) for k, v in self.bins.items()}),
            }
        )

    def load_state(self, db_path: str = "data/pakakumi_state.db") -> bool:
        """Load distribution analyzer state from database."""
        from persistence import safe_read
        import json
        result = safe_read(db_path, "distribution_state", ["crash_history", "bins"])
        if not result:
            return False
        try:
            self.crash_history = json.loads(result["crash_history"])
            self.bins = {float(k): tuple(v) for k, v in json.loads(result["bins"]).items()}
            return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not load distribution state: {e}")
            return False


class CalibrationMonitor:
    def __init__(self, window: int = 100):
        self.window = window
        self._buffer: dict = {}

    def record(self, target: float, predicted_prob: float, won: bool):
        if target not in self._buffer:
            self._buffer[target] = deque(maxlen=self.window)
        self._buffer[target].append({"pred": predicted_prob, "won": won})

    def get_calibration(self, target: float) -> dict:
        buf = self._buffer.get(target, [])
        n = len(buf)
        if n < 10:
            return {"n_samples": n, "calibration_error": 0.0, "drift_detected": False}

        mean_pred = sum(r["pred"] for r in buf) / n
        mean_actual = sum(1 for r in buf if r["won"]) / n
        cal_error = mean_pred - mean_actual
        drift = abs(cal_error) > 0.10

        return {
            "n_samples": n,
            "mean_predicted": round(mean_pred, 4),
            "mean_actual": round(mean_actual, 4),
            "calibration_error": round(cal_error, 4),
            "drift_detected": drift,
            "over_confident": cal_error > 0.05,
            "under_confident": cal_error < -0.05,
        }

    def get_all_calibrations(self) -> dict:
        return {t: self.get_calibration(t) for t in self._buffer}

    def get_drift_targets(self) -> list:
        return [
            t for t, cal in self.get_all_calibrations().items()
            if cal.get("drift_detected", False)
        ]

    def save_state(self, db_path: str = None) -> None:
        """Save calibration monitor state to database."""
        import config as _config
        if db_path is None:
            db_path = _config.STATE_DB_PATH
        import json
        with _config.get_state_connection(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calibration_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    buffer TEXT NOT NULL,
                    window INTEGER NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            buffer_serializable = {
                str(t): [{"pred": float(r["pred"]), "won": bool(r["won"])} for r in deque_list]
                for t, deque_list in self._buffer.items()
            }
            buffer_json = json.dumps(buffer_serializable)
            conn.execute("""
                INSERT OR REPLACE INTO calibration_state (id, buffer, window)
                VALUES (1, ?, ?)
            """, (buffer_json, self.window))
            conn.commit()

    def load_state(self, db_path: str = None) -> bool:
        """Load calibration monitor state from database."""
        import config as _config
        if db_path is None:
            db_path = _config.STATE_DB_PATH
        if not os.path.exists(db_path):
            return False
        import json
        try:
            with _config.get_state_connection(db_path) as conn:
                cursor = conn.execute(
                    "SELECT buffer, window FROM calibration_state WHERE id = 1"
                )
                row = cursor.fetchone()
                if not row:
                    return False
                buffer_data = json.loads(row[0])
                self.window = row[1]
                self._buffer = {
                    float(t): deque(records, maxlen=self.window)
                    for t, records in buffer_data.items()
                }
                return True
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Could not load calibration state: {e}")
            return False
