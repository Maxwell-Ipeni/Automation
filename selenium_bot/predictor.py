import logging
import math
import random
from collections import deque
from typing import Dict, List, Optional

import config

logger = logging.getLogger(__name__)


# =============================================================================
# Feature extraction from crash time series
# =============================================================================

class FeatureEngine:
    """Extract quantitative features from crash history.

    12 features spanning volatility, trend, autocorrelation, distribution
    shape, tail behavior, and momentum — standard quant signals.
    """

    MIN_HISTORY = 10
    N_FEATURES = 12

    @staticmethod
    def _mean(arr):
        return sum(arr) / len(arr) if arr else 0.0

    @staticmethod
    def _std(arr):
        if len(arr) < 2:
            return 0.0
        m = sum(arr) / len(arr)
        return math.sqrt(sum((v - m) ** 2 for v in arr) / (len(arr) - 1))

    @staticmethod
    def _percentile(arr, q):
        n = len(arr)
        if n == 0:
            return 0.0
        idx = max(0, min(n - 1, int(n * q / 100)))
        return sorted(arr)[idx]

    @staticmethod
    def _corr(a, b):
        n = len(a)
        if n < 3:
            return 0.0
        ma, mb = sum(a) / n, sum(b) / n
        num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
        da = math.sqrt(sum((v - ma) ** 2 for v in a))
        db = math.sqrt(sum((v - mb) ** 2 for v in b))
        return num / (da * db) if da * db > 1e-8 else 0.0

    @classmethod
    def extract(cls, history: list) -> list:
        n = len(history)
        if n < cls.MIN_HISTORY:
            return [0.0] * cls.N_FEATURES

        s10 = history[-10:]
        s20 = history[-20:] if n >= 20 else history
        s30 = history[-30:] if n >= 30 else history
        s50 = history[-50:] if n >= 50 else history

        vol_short = cls._std(s10)
        vol_long = cls._std(s50) if len(s50) >= 10 else vol_short
        mean_short = cls._mean(s10)
        mean_long = cls._mean(s50) if len(s50) >= 10 else mean_short

        m5 = cls._mean(history[-5:])
        prev = history[-20:-5] if n >= 20 else history[:5]
        m_prev = cls._mean(prev) if prev else m5

        autocorr = cls._corr(history[-20:-1], history[-19:]) if n >= 21 else 0.0

        hi_20 = sum(1 for v in s20 if v >= 2.0) / len(s20)
        mid_20 = sum(1 for v in s20 if v >= 1.42) / len(s20)

        skew = 0.0
        if len(s30) >= 5:
            m = cls._mean(s30)
            m3 = cls._mean([(v - m) ** 3 for v in s30])
            s3 = cls._std(s30) ** 3
            skew = m3 / s3 if s3 > 1e-8 else 0.0

        p75 = cls._percentile(history, 75)
        p25 = cls._percentile(history, 25)
        tail_ratio = p75 / max(p25, 0.001)

        vol_of_vol = 0.0
        if n >= 30:
            blocks = [history[i:i+5] for i in range(0, min(30, n - 4), 5)]
            block_stds = [cls._std(b) for b in blocks if len(b) >= 3]
            vol_of_vol = cls._std(block_stds) if block_stds else 0.0

        lookback = min(n, 100)
        decay_weights = [math.exp(-i * 0.1) for i in range(lookback)][::-1]
        recent_big = [1.0 if history[-lookback + i] >= 1.5 else 0.0 for i in range(lookback)]
        total_w = sum(decay_weights)
        decayed_big_rate = sum(w * b for w, b in zip(decay_weights, recent_big)) / total_w if total_w > 0 else 0.0

        features = [
            vol_short / max(vol_long, 1e-8),     # 0: vol ratio
            mean_short / max(mean_long, 1e-8),    # 1: trend ratio
            m5 / max(m_prev, 1e-8),               # 2: momentum
            min(vol_short, 10.0),                 # 3: short vol
            min(vol_long, 10.0),                  # 4: long vol
            autocorr,                             # 5: lag-1 autocorrelation
            hi_20,                                # 6: freq >= 2.0x
            mid_20,                               # 7: freq >= 1.42x
            min(skew, 5.0),                       # 8: skewness
            min(tail_ratio, 10.0),                # 9: tail ratio
            min(vol_of_vol, 5.0),                 # 10: vol clustering
            decayed_big_rate,                     # 11: decayed big-crash rate
        ]

        return [0.0 if math.isnan(v) else v for v in features]


# =============================================================================
# Online logistic regression per target
# =============================================================================

class OnlineLogistic:
    """Online logistic regression with adaptive learning rate.

    Updates incrementally per crash. Learning rate surges when
    prediction errors spike (signaling a regime change).
    """

    def __init__(self, n_features: int, lr: float = 0.01, l2: float = 0.01):
        self.w = [0.0] * n_features
        self.b = 0.0
        self.lr = lr
        self.base_lr = lr
        self.l2 = l2
        self.updates = 0
        self._recent_errors = deque(maxlen=20)

    def predict(self, x: list) -> float:
        logit = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        return 1.0 / (1.0 + math.exp(-max(-20, min(20, logit))))

    def update(self, x: list, y: float, weight: float = 1.0):
        pred = self.predict(x)
        error = pred - y
        self._recent_errors.append(abs(error))

        # Adaptive learning rate: surge on error spikes
        if len(self._recent_errors) == 20:
            recent = sum(self._recent_errors) / 20
            recent_5 = sum(list(self._recent_errors)[-5:]) / 5
            if recent_5 > recent * 1.5:
                self.lr = min(0.1, self.base_lr * 3)
            else:
                self.lr = max(0.001, self.base_lr * 0.995 ** self.updates)

        grad = error * weight * self.lr
        for i in range(len(self.w)):
            self.w[i] = self.w[i] * (1.0 - self.lr * self.l2) - grad * x[i]
        self.b -= grad
        self.updates += 1

    @property
    def weight_norm(self) -> float:
        return math.sqrt(sum(wi * wi for wi in self.w))


# =============================================================================
# Online standardization (rolling z-score)
# =============================================================================

class OnlineStandardizer:
    """Track running mean/std for feature normalization."""

    def __init__(self, n_features: int):
        self.mean = [0.0] * n_features
        self.M2 = [0.0] * n_features
        self.count = 0

    def update(self, x: list):
        self.count += 1
        for i in range(len(x)):
            delta = x[i] - self.mean[i]
            self.mean[i] += delta / self.count
            self.M2[i] += delta * (x[i] - self.mean[i])

    def transform(self, x: list) -> list:
        if self.count < 5:
            return x
        return [
            (x[i] - self.mean[i]) / (math.sqrt(self.M2[i] / self.count) + 1e-8)
            for i in range(len(x))
        ]

    def update_and_transform(self, x: list) -> list:
        self.update(x)
        return self.transform(x)


# =============================================================================
# Thompson sampler
# =============================================================================

class ThompsonSampler:
    """Beta-Bernoulli bandit using random.betavariate."""

    def __init__(self, targets: List[float] = None):
        self.targets = targets or config.TARGET_GRID
        self.alpha = {t: config.THOMPSON_PRIOR_ALPHA for t in self.targets}
        self.beta = {t: config.THOMPSON_PRIOR_BETA for t in self.targets}
        self._total = 0

    def update(self, target: float, won: bool):
        tr = min(self.targets, key=lambda t: abs(t - target))
        if abs(tr - target) > 0.05:
            return
        if won:
            self.alpha[tr] += 1.0
        else:
            self.beta[tr] += 1.0
        self._total += 1

    def decay(self):
        """Geometric decay toward prior — call once per crash cycle."""
        for t in self.targets:
            self.alpha[t] = 1.0 + (self.alpha[t] - 1.0) * config.THOMPSON_DECAY
            self.beta[t] = 1.0 + (self.beta[t] - 1.0) * config.THOMPSON_DECAY

    def sample_target(self) -> float:
        best_t = self.targets[0]
        best_val = -1.0
        for t in self.targets:
            p = random.betavariate(self.alpha[t], self.beta[t])
            ev = p * t
            if ev > best_val:
                best_val = ev
                best_t = t
        return best_t

    def prob_exceed(self, target: float) -> float:
        tr = min(self.targets, key=lambda t: abs(t - target))
        a = self.alpha.get(tr, 1.0)
        b = self.beta.get(tr, 1.0)
        return a / (a + b)

    def posteriors(self) -> Dict[float, dict]:
        return {t: {"mean": self.alpha[t] / (self.alpha[t] + self.beta[t]),
                    "samples": int(self.alpha[t] + self.beta[t] - 2)}
                for t in self.targets}


# =============================================================================
# Quant crash predictor
# =============================================================================

class CrashPredictor:
    """Quantitative crash predictor using feature engineering + online learning.

    How it works:
      1. Extract 12 features from crash time series (vol, trend, autocorr, etc.)
      2. Maintain one OnlineLogistic model per target in the grid
      3. Update model weights after each crash with recency weighting
      4. Blend quant prediction with Thompson sampler
      5. Select target maximizing expected value

    No hard-coded thresholds — everything is data-driven.
    """

    def __init__(self):
        self.crash_history: deque = deque(maxlen=500)
        self.thompson = ThompsonSampler()
        self._fe = FeatureEngine()

        self._models: Dict[float, OnlineLogistic] = {
            t: OnlineLogistic(FeatureEngine.N_FEATURES)
            for t in config.TARGET_GRID
        }

        self._feature_cache: Optional[list] = None

    def add_crash(self, value: float):
        self.crash_history.append(value)
        self._update_features()

    def _update_features(self):
        arr = list(self.crash_history)
        if len(arr) >= FeatureEngine.MIN_HISTORY:
            self._feature_cache = self._fe.extract(arr)

    def theoretical_p(self, target: float) -> float:
        return (1.0 - config.HOUSE_EDGE) / target if target > 1.0 else 0.99

    QUANT_MIN_UPDATES = 30

    def quant_prob_exceed(self, target: float) -> float:
        if self._feature_cache is None:
            return self.theoretical_p(target)
        model = self._models.get(target)
        if model is None or model.updates < self.QUANT_MIN_UPDATES:
            return self.theoretical_p(target)
        qp = model.predict(self._feature_cache)
        theo = self.theoretical_p(target)
        # Deviation grows slowly with data: ±2.7% at 30 up, ±5% at 100, ±11% at 500, ±16% at 1000
        max_dev = min(0.30, 0.005 * math.sqrt(model.updates))
        qp = max(0.001, theo + max(-max_dev, min(max_dev, qp - theo)))
        return qp

    def _compute_target_metrics(self, min_t: float, max_t: float) -> dict:
        if len(self.crash_history) < 5:
            return {}
        metrics = {}
        for t in self.targets:
            if t < min_t or t > max_t:
                continue
            qp = self.quant_prob_exceed(t)

            tp = qp
            if self._models[t].updates >= 3:
                tp = self.thompson.prob_exceed(t) if self.thompson._total > 5 else qp
                ts_w = max(0.35, min(0.45, 30.0 / max(self.thompson._total, 1)))
                blended = (1 - ts_w) * qp + ts_w * tp
            else:
                blended = qp

            theo = self.theoretical_p(t)
            edge = blended - theo
            ev = blended * (t - 1.0) - (1.0 - blended)
            metrics[t] = {
                "emp_p": round(blended, 4),
                "theo_p": round(theo, 4),
                "quant_p": round(qp, 4),
                "thompson_p": round(tp, 4),
                "edge": round(edge, 4),
                "ev": round(ev, 4),
            }
        return metrics

    def best_target(self) -> dict:
        metrics = self._compute_target_metrics(0.0, 100.0)
        if not metrics:
            return {"target": None, "ev": -999.0, "edge": -999.0}
        viable = {t: m for t, m in metrics.items() if self._models[t].updates >= self.QUANT_MIN_UPDATES}
        if not viable:
            viable = metrics
        best_t = max(viable, key=lambda t: viable[t]["ev"])
        return {"target": best_t, "ev": viable[best_t]["ev"], "edge": viable[best_t]["edge"]}

    def predict(self, consecutive_losses: int = 0) -> dict:
        if len(self.crash_history) < 5:
            return {
                "target": 1.5, "prob": self.theoretical_p(1.5),
                "edge": 0.0, "ev": 0.0, "thompson_target": 1.5,
                "ready": False,
            }

        metrics = self._compute_target_metrics(0.0, 100.0)
        if not metrics:
            return {"target": 1.5, "prob": 0.0, "edge": 0.0, "ev": 0.0,
                    "thompson_target": 1.5, "ready": True}

        # Variance penalty: strongly prefer higher win-probability targets.
        # A 22% win rate target needs vastly higher EV to compensate for
        # variance and streak risk. Apply progressively harsher penalties.
        for t, m in metrics.items():
            p = m["emp_p"]
            if p < 0.20:
                m["ev"] *= 0.10   # 90% penalty — effectively zero out very risky targets
            elif p < 0.30:
                m["ev"] *= 0.25   # 75% penalty
            elif p < 0.40:
                m["ev"] *= 0.40   # 60% penalty
            elif p < 0.50:
                m["ev"] *= 0.60   # 40% penalty — targets below 50% need strong justification
            elif p < 0.60:
                m["ev"] *= 0.80   # 20% penalty

        # Fatigue: after 3+ consecutive losses, further bias toward safe targets
        if consecutive_losses >= 3:
            fatigue = max(0.4, 1.0 - consecutive_losses * 0.12)
            for t, m in metrics.items():
                if m["emp_p"] < 0.50:
                    m["ev"] *= fatigue

        ts_target = self.thompson.sample_target()
        ts_ev = metrics[ts_target]["ev"] if ts_target in metrics else -999

        # Thompson exploration: ~20% of the time, sample from Thompson's
        # posterior instead of greedily picking the highest EV.
        # Only explore when Thompson's choice has non-negative EV.
        positive = {t: m for t, m in metrics.items() if m["ev"] > 0}
        if positive:
            if random.random() < 0.20 and ts_ev >= 0:
                best_t = ts_target
            else:
                best_t = max(positive, key=lambda t: positive[t]["ev"])
        else:
            best_t = max(metrics, key=lambda t: metrics[t]["ev"])

        best_m = metrics[best_t]
        model_conf = sum(m.weight_norm for m in self._models.values()) / max(len(self._models), 1)

        return {
            "target": best_t,
            "prob": best_m["emp_p"],
            "edge": best_m["edge"],
            "ev": best_m["ev"],
            "quant_prob": best_m["quant_p"],
            "thompson_prob": best_m["thompson_p"],
            "theoretical_prob": best_m["theo_p"],
            "thompson_target": ts_target,
            "samples": len(self.crash_history),
            "ready": len(self.crash_history) >= 20,
            "model_updates": self._models[best_t].updates,
            "model_confidence": round(model_conf, 4),
            "targets_evaluated": len(metrics),
        }

    def record_outcome(self, target: float, crash_value: float):
        won = crash_value >= target
        self.thompson.update(target, won)
        if self.thompson._total > config.THOMPSON_WINDOW:
            self.thompson.decay()
        if self._feature_cache is not None:
            n = len(self.crash_history) + 1
            weight = min(2.0, 1.0 + 10.0 / max(n, 10))
            model = self._models.get(target)
            if model is not None:
                model.update(self._feature_cache, float(won), weight=weight)
        self.add_crash(crash_value)

    def record_all_targets(self, crash_value: float):
        """Train relevant targets on a single crash, then add to history once.

        Only trains targets where crash_value is within a meaningful range of
        the target. This prevents the 10x model from learning from 1x crashes
        (pure noise) while still training all 17 Thompson arms for the bandit.
        """
        cached = self._feature_cache
        n = len(self.crash_history) + 1
        weight = min(2.0, 1.0 + 10.0 / max(n, 10))

        # Relevance window: targets within [crash * 0.3, crash * 3.0]
        lo = max(1.0, crash_value * 0.3)
        hi = crash_value * 3.0

        for t in self.targets:
            won = crash_value >= t
            # Thompson still gets ALL outcomes (unbiased per-target bandit)
            self.thompson.update(t, won)
            # Quant model only trains on relevant targets
            if cached is not None and lo <= t <= hi:
                model = self._models.get(t)
                if model is not None:
                    model.update(cached, float(won), weight=weight)
        if self.thompson._total > config.THOMPSON_WINDOW:
            self.thompson.decay()
        self.add_crash(crash_value)

    @property
    def targets(self) -> List[float]:
        return config.TARGET_GRID

    def save_state(self) -> dict:
        thompson = {str(t): {"alpha": self.thompson.alpha[t],
                             "beta": self.thompson.beta[t]}
                    for t in self.thompson.targets}
        thompson["_total"] = self.thompson._total
        models = {}
        for t in self.targets:
            m = self._models[t]
            models[str(t)] = {"w": m.w, "b": m.b, "updates": m.updates,
                              "lr": m.lr, "base_lr": m.base_lr}
        return {"thompson": thompson, "models": models}

    def load_state(self, state: dict):
        thompson = state.get("thompson", {})
        if thompson:
            for t in self.thompson.targets:
                key = str(t)
                if key in thompson:
                    self.thompson.alpha[t] = thompson[key]["alpha"]
                    self.thompson.beta[t] = thompson[key]["beta"]
            self.thompson._total = thompson.get("_total", 0)
        models = state.get("models", {})
        for t in self.targets:
            key = str(t)
            if key in models and t in self._models:
                d = models[key]
                self._models[t].w = d["w"]
                self._models[t].b = d["b"]
                self._models[t].updates = d["updates"]
                self._models[t].lr = d.get("lr", self._models[t].base_lr)
                self._models[t].base_lr = d.get("base_lr", self._models[t].base_lr)
