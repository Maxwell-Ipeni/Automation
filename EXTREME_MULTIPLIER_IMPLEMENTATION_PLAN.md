# Implementation Plan: Extreme Multiplier Handling

## Current State

The system currently:
- Evaluates targets only at `[1.35, 1.42, 1.50, 2.0]` in `market_analyzer.py:98`
- Caps all targets at **3.0x max** in `strategy.py:143`
- Does NOT model the tail distribution (>10x)
- Does NOT have Thompson sampler support for high multipliers (TARGET_GRID only goes to 3.0x)

---

## Enhancement 1: High-Multiplier Detection Mode

### What
Add explicit support for evaluating and betting on high multipliers (5x, 10x, 20x).

### Changes

**`thompson_sampler.py`** - Extend `TARGET_GRID`:
```python
HIGH_MULTIPLIER_TARGETS = [
    5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0
]
TARGET_GRID = [
    1.05, 1.06, 1.07, 1.08, 1.09, 1.10,
    1.12, 1.15, 1.18, 1.20, 1.25, 1.30, 1.35,
    1.42, 1.50, 1.60, 1.75, 1.80, 1.90, 2.00,
    2.50, 3.00, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0
]
```

**`market_analyzer.py`** - Add high targets to edge analysis:
```python
targets = [1.35, 1.42, 1.50, 2.0, 5.0, 10.0, 20.0, 50.0]
```
Also add a new method `analyze_high_multipliers()` that specifically evaluates >5x crash frequency.

**`strategy.py`** - Allow adaptive target ceiling:
```python
MAX_TARGET_NORMAL = 3.0
MAX_TARGET_BULLISH = 10.0
# During bullish regime with high confidence, allow higher targets
if regime == "bullish" and regime_conf > 0.6 and coherence > 0.5:
    max_target = MAX_TARGET_BULLISH
else:
    max_target = MAX_TARGET_NORMAL
target = max(1.05, min(max_target, round(target, 2)))
```

**`prediction_fusion.py`** - New `HighMultiplierPredictor`:
```python
class HighMultiplierPredictor:
    def evaluate(self, crash_history: list, qstate) -> OracleSignal:
        # Count crashes > 5x, > 10x in recent history
        # If high_freq > expected AND qstate shows bullish regime
        # AND coherence high -> high confidence BET on 10x+ targets
```

---

## Enhancement 2: Tail Risk Modeling (Extreme Value Theory)

### What
Use Extreme Value Theory (EVT) to model the probability of >10x crashes.

### Changes

**`distribution_analyzer.py`** - Add EVT methods:
```python
def extreme_value_analysis(self, threshold: float = 10.0) -> dict:
    """
    Generalized Pareto Distribution (GPD) for tail modeling.
    Models P(crash > threshold | crash > threshold_observed)
    """
    # Use Peaks-Over-Threshold (POT) method
    # Fit GPD to crashes exceeding threshold
    # Return: shape parameter, scale parameter, return_level, prob_exceed
```

**`config.py`** - Add EVT config:
```python
EVT_THRESHOLD = 10.0  # Analyze crashes above 10x
EVT_TAIL_CONFIDENCE_BOOST = 0.15  # Boost confidence when tail is favorable
```

**`prediction_fusion.py`** - New `TailRiskPredictor`:
```python
class TailRiskPredictor:
    def evaluate(self, chi2_report: dict, ev_analysis: dict) -> OracleSignal:
        # If chi2 reject (manipulation suspected) AND extreme crashes
        # If tail analysis shows favorable EVT params (shape > 0 = heavy tail)
        # High confidence signal for high multiplier targets
```

---

## Enhancement 3: Adaptive Target Range

### What
Dynamically adjust the target range based on market regime and conditions.

### Changes

**`strategy.py`** - Add adaptive target logic in `evaluate()`:
```python
def _compute_adaptive_target_ceiling(self, regime, regime_conf, coherence, momentum):
    """Compute max viable target based on market conditions."""
    base_ceiling = 3.0

    # Bullish regime with high confidence -> extend to 10x
    if regime == "bullish" and regime_conf > 0.6 and coherence > 0.4:
        if momentum > 0.2:  # Rising momentum
            return 20.0
        return 10.0

    # Neutral with high coherence -> allow 5x
    if regime == "neutral" and coherence > 0.6:
        return 5.0

    # Volatile -> reduce to 2.0
    if regime == "volatile":
        return 2.0

    return base_ceiling
```

**`config.py`** - Add adaptive settings:
```python
ADAPTIVE_TARGET_ENABLED = True
REGIME_HIGH_MULTIPLIER_THRESHOLD = 0.60  # regime_conf threshold
COHERENCE_HIGH_MULTIPLIER_THRESHOLD = 0.40
MOMENTUM_HIGH_MULTIPLIER_BOOST = 0.20
```

**`prediction_fusion.py`** - Update `MarketRegimePredictor`:
```python
class MarketRegimePredictor:
    def evaluate(self, regime: str, market_confidence: float, qstate=None) -> OracleSignal:
        # Add high multiplier detection:
        # If regime == "bullish" AND qstate.bullish_prob > 0.7
        # Return BET with confidence 0.75 for high targets
        # Add new signal: "HIGH_MULT" for 10x+ targets
```

---

## Enhancement 4: Crash Point Prediction via Thompson Sampler

### What
Use the Thompson sampler to predict specific crash points (not just binary win/loss).

### Changes

**`thompson_sampler.py`** - Major enhancement:
```python
class ThompsonTargetSampler:
    def predict_crash_range(self, confidence: float = 0.8) -> dict:
        """
        Predict crash point range based on posterior distribution.
        Returns: {target: probability_of_exceeding, ...}
        """
        # Sample 1000 times from Beta posteriors
        # For each target, calculate P(crash >= target)
        # Return sorted by probability

    def get_crash_point_estimate(self, percentile: float = 0.5) -> float:
        """
        Get crash point estimate at given percentile.
        0.5 = median, 0.9 = 90th percentile (aggressive)
        """
        samples = []
        for t in self.targets:
            for _ in range(100):
                samples.append(np.random.beta(self.alpha[t], self.beta[t]) * t)
        return np.percentile(samples, percentile * 100)

    def sample_with_context(self, context: dict) -> float:
        """
        Context-aware sampling.
        Context includes: regime, momentum, consecutive_wins/losses
        Adjust priors based on context before sampling.
        """
        adjusted_alpha = self.alpha.copy()
        adjusted_beta = self.beta.copy()

        # Context adjustments
        if context.get("regime") == "bullish":
            for t in self.targets:
                if t >= 5.0:  # Boost high targets in bullish
                    adjusted_alpha[t] *= 1.2
                elif t <= 2.0:
                    adjusted_beta[t] *= 1.1

        if context.get("consecutive_wins", 0) >= 3:
            for t in self.targets:
                if t >= 10.0:  # High target more likely after wins
                    adjusted_alpha[t] *= 1.3

        # Sample from adjusted posteriors
        samples = {t: np.random.beta(adjusted_alpha[t], adjusted_beta[t]) for t in self.targets}
        return max(samples, key=samples.get)
```

**`strategy.py`** - Use crash point prediction:
```python
# In evaluate() method:
if config.USE_THOMPSON_CRASH_PREDICTION:
    # Get Thompson sampler's crash point estimate
    crash_estimate = self.thompson_sampler.get_crash_point_estimate(percentile=0.7)
    # Adjust target to be below predicted crash point
    target = min(target, crash_estimate * 0.9)  # 10% margin

    # Or use context-aware sampling
    context = {
        "regime": regime,
        "momentum": momentum,
        "consecutive_wins": self.consecutive_wins,
        "consecutive_losses": self.consecutive_losses,
    }
    sampled_target = self.thompson_sampler.sample_with_context(context)
```

**`predictor.py`** - Add crash point prediction method:
```python
def predict_crash_point(self, percentile: float = 0.5) -> dict:
    """Return crash point predictions using all available methods."""
    ts_estimate = self.thompson_sampler.get_crash_point_estimate(percentile)
    ev_analysis = self.dist_analyzer.extreme_value_analysis()

    return {
        "thompson_median": ts_estimate,
        "thompson_90th": self.thompson_sampler.get_crash_point_estimate(0.9),
        "evt_return_level": ev_analysis.get("return_level_100"),
        "regime": self.qstate.observe(),
        "confidence": self.qstate.confidence(),
    }
```

---

## Implementation Order

### Phase 1: High-Multiplier Detection Mode
1. Extend `TARGET_GRID` in `thompson_sampler.py`
2. Add high targets to `market_analyzer.py` edge analysis
3. Update `strategy.py` target ceiling logic
4. Create `HighMultiplierPredictor` in `prediction_fusion.py`

### Phase 2: Tail Risk Modeling
1. Add EVT methods to `distribution_analyzer.py`
2. Create `TailRiskPredictor` in `prediction_fusion.py`
3. Integrate EVT results into fusion oracle

### Phase 3: Adaptive Target Range
1. Add adaptive config settings to `config.py`
2. Implement `_compute_adaptive_target_ceiling()` in `strategy.py`
3. Update `MarketRegimePredictor` for high-multiplier signals

### Phase 4: Crash Point Prediction
1. Enhance `ThompsonTargetSampler` with prediction methods
2. Add `predict_crash_point()` to `predictor.py`
3. Integrate crash point prediction into strategy evaluation

---

## Testing Plan

1. **Historical backtest** - Run against last 1000 crashes
2. **Session test** - Run 5 compound sessions with new logic
3. **High-multiplier test** - Force bullish regime simulation
4. **EVT validation** - Compare predicted vs actual tail probabilities

---

## Risk Considerations

- **Higher targets = higher variance** - Session manager may see more drawdowns
- **Recommended**: Start with conservative settings, then increase
- **Config flags** to disable each enhancement independently