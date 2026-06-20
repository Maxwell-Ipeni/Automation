import logging
from collections import deque
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class MidRoundCashoutEngine:
    """
    Mid-round cashout decision engine.

    Signals considered:
    1. Tick velocity - accelerating deltas = crash approaching
    2. Cashout rate spike - mass cashout = danger signal
    3. Time-in-round - longer rounds more likely to crash
    4. P1-P6 pattern severity - existing pattern detection
    5. Trailing stop - lock profits above threshold
    6. EV comparison - cashout now vs hold for higher
    """

    TICK_LEAK_CRITICAL_MS = 5
    TICK_LEAK_WARNING_MS = 20
    VELOCITY_SPIKE_THRESHOLD = -5
    ACCELERATION_SPIKE_THRESHOLD = -3
    CASHIOUT_RATE_WARNING = 5
    CASHIOUT_RATE_CRITICAL = 10

    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.tick_deltas_history = deque(maxlen=50)
        self.cashout_timestamps = deque(maxlen=100)
        self.round_start_ms = None
        self.target_mult = None
        self.cashout_target = None
        self.initial_bet = 0
        self.round_active = False

    def _default_config(self):
        return {
            "DYNAMIC_CASHOUT_ENABLED": True,
            "CASHOUT_P1_IMMEDIATE": True,
            "CASHOUT_P2_EARLY": True,
            "CASHOUT_P4_IMMEDIATE": True,
            "CASHOUT_TRAILING_STOP": True,
            "CASHOUT_MIN_MULTIPLIER": 1.20,
            "CASHOUT_MAX_WAIT_MS": 2000,
            "VELOCITY_WEIGHT": 0.3,
            "CASHIOUT_RATE_WEIGHT": 0.2,
            "TIME_WEIGHT": 0.2,
            "PATTERN_WEIGHT": 0.3,
        }

    def start_round(self, round_start_ms: float, target: float, cashout_target: float, bet_amount: float):
        """Called when a new round starts with a bet placed."""
        self.round_start_ms = round_start_ms
        self.target_mult = target
        self.cashout_target = cashout_target
        self.initial_bet = bet_amount
        self.round_active = True
        self.tick_deltas_history.clear()
        self.cashout_timestamps.clear()

    def record_tick(self, tick_delta_ms: float, current_multiplier: float):
        """Record a tick delta and check if we should cash out."""
        self.tick_deltas_history.append(tick_delta_ms)

    def record_cashout_event(self, timestamp_ms: float):
        """Record that a player cashed out (for crowd sentiment)."""
        self.cashout_timestamps.append(timestamp_ms)

    def should_cashout(self,
                       current_mult: float,
                       tick_delta_ms: float,
                       patterns: dict,
                       ws_latency_ms: float = 0) -> Tuple[bool, float, str]:
        """
        Evaluate whether to cash out now.

        Args:
            current_mult: Current multiplier
            tick_delta_ms: Time since last tick
            patterns: Dict with pattern severities from scan_patterns()
            ws_latency_ms: WebSocket latency

        Returns:
            (cashout_now, confidence, reason)
        """
        if not self.round_active or current_mult < self.config["CASHOUT_MIN_MULTIPLIER"]:
            return False, 0.0, "NOT_ACTIVE"

        reason = "HOLD"
        confidence = 0.0

        # P1 Critical: Tick leak <= 5ms
        if self.config["CASHOUT_P1_IMMEDIATE"] and tick_delta_ms <= self.TICK_LEAK_CRITICAL_MS:
            return True, 0.95, "P1_TICK_LEAK"

        # P2: Consecutive profits with no cashouts
        if self.config["CASHOUT_P2_EARLY"]:
            p2_severity = patterns.get("P2", 0)
            if p2_severity and p2_severity.value >= 2:
                return True, 0.80, f"P2_SEVERITY_{p2_severity}"

        # P4: Dead air detection
        if self.config["CASHOUT_P4_IMMEDIATE"]:
            p4_severity = patterns.get("P4", 0)
            if p4_severity and p4_severity.value >= 3:
                return True, 0.90, f"P4_DEAD_AIR"

        # Trailing stop: multiplier >= dynamically-derived cashout target
        if self.config["CASHOUT_TRAILING_STOP"] and self.cashout_target is not None:
            if current_mult >= self.cashout_target:
                return True, 0.85, f"TRAILING_STOP_{current_mult:.2f}x"
            # Early approach: close to target AND velocity worsening → lock profits
            if (current_mult >= self.cashout_target * 0.9
                and current_mult >= 1.3
                and tick_delta_ms <= self.TICK_LEAK_WARNING_MS):
                return True, 0.65, f"TARGET_APPROACH_{current_mult:.2f}x"

        # Tick velocity analysis
        tick_velocity = self._compute_tick_velocity()
        vel_confidence, vel_reason = 0.0, "STABLE"
        if tick_velocity is not None:
            vel_confidence, vel_reason = self._evaluate_tick_velocity(tick_velocity, current_mult)

        # Tick acceleration analysis (leading indicator of imminent crash)
        tick_acceleration = self._compute_tick_acceleration()
        acc_confidence, acc_reason = 0.0, "STABLE"
        if tick_acceleration is not None:
            acc_confidence, acc_reason = self._evaluate_tick_acceleration(
                tick_acceleration, tick_velocity, current_mult
            )

        # Cashout rate analysis
        cashout_rate = self._compute_cashout_rate()
        rate_confidence, rate_reason = 0.0, "NORMAL"
        if cashout_rate is not None:
            rate_confidence, rate_reason = self._evaluate_cashout_rate(cashout_rate, current_mult)

        # Time-in-round risk
        time_confidence, time_reason = self._evaluate_time_risk(current_mult)

        # Fused signal: weighted combination of all soft signals
        fused = (
            vel_confidence * 0.25 +
            acc_confidence * 0.30 +
            rate_confidence * 0.20 +
            time_confidence * 0.25
        )
        confidence = fused
        if fused >= 0.5:
            reason = f"FUSED_{fused:.2f}"
            return True, confidence, reason

        return False, 0.0, "HOLD"

    def _compute_tick_velocity(self) -> Optional[float]:
        """Compute tick delta velocity (rate of change of delta interval)."""
        if len(self.tick_deltas_history) < 3:
            return None
        recent = list(self.tick_deltas_history)[-5:]
        if len(recent) < 2:
            return None
        return recent[-1] - recent[-2]

    def _compute_tick_acceleration(self) -> Optional[float]:
        """Compute tick delta acceleration (rate of change of velocity)."""
        if len(self.tick_deltas_history) < 4:
            return None
        recent = list(self.tick_deltas_history)[-6:]
        if len(recent) < 3:
            return None
        vel_1 = recent[-1] - recent[-2]
        vel_2 = recent[-2] - recent[-3]
        return vel_1 - vel_2

    def _evaluate_tick_acceleration(
        self, acceleration: float, velocity: Optional[float], current_mult: float
    ) -> Tuple[float, str]:
        """
        Evaluate tick acceleration as leading crash indicator.

        Positive acceleration (velocity becoming more negative) = crash imminent.
        Highest confidence when velocity is also negative (deltas both fast AND accelerating).
        """
        recent = list(self.tick_deltas_history)[-3:] if self.tick_deltas_history else []
        avg_delta = sum(recent) / len(recent) if recent else 100

        # Strong signal: both velocity negative AND acceleration positive
        if velocity is not None and velocity < -5 and acceleration > 3 and avg_delta < 25:
            conf = min(0.90, (abs(velocity) / 20.0 + acceleration / 10.0) / 2)
            return conf, f"TICK_ACCEL_{acceleration:.1f}_VEL_{velocity:.1f}"

        # Acceleration alone (deltas shrinking faster, regardless of velocity)
        if acceleration > 5 and avg_delta < 20:
            conf = min(0.75, acceleration / 12.0)
            return conf, f"TICK_ACCEL_{acceleration:.1f}"

        if acceleration > 2 and avg_delta < 15:
            conf = min(0.60, acceleration / 8.0)
            return conf, f"TICK_ACCEL_{acceleration:.1f}"

        return 0.0, "STABLE"

    def _compute_cashout_rate(self) -> Optional[float]:
        """
        Compute cashouts per second in recent window.
        Returns None if insufficient data.
        """
        if len(self.cashout_timestamps) < 2:
            return None
        if self.round_start_ms is None:
            return None
        timestamps = list(self.cashout_timestamps)
        if len(timestamps) < 2:
            return None
        time_span_s = (timestamps[-1] - timestamps[0]) / 1000.0
        if time_span_s < 0.1:
            return None
        return len(timestamps) / time_span_s

    def _evaluate_tick_velocity(self, velocity: float, current_mult: float) -> Tuple[float, str]:
        """
        Evaluate tick velocity signal.

        Negative velocity = deltas getting shorter = crash approaching
        Positive velocity = deltas getting longer = round stabilizing

        Only trigger if velocity is strongly negative AND recent deltas are small.
        """
        recent = list(self.tick_deltas_history)[-3:] if self.tick_deltas_history else []
        avg_delta = sum(recent) / len(recent) if recent else 100

        # Only trigger if velocity is strongly negative AND average delta is small
        # Normal round: deltas decrease gradually from ~100ms to ~50ms as crash approaches
        # Crash imminent: deltas become very small (<20ms) AND accelerating downward
        if velocity <= -10 and avg_delta < 30:
            confidence = min(0.85, abs(velocity) / 25.0)
            return confidence, f"TICK_VELOCITY_{velocity:.1f}"
        elif velocity <= -5 and avg_delta < 15:
            confidence = min(0.70, abs(velocity) / 15.0)
            return confidence, f"TICK_VELOCITY_{velocity:.1f}"
        return 0.0, "STABLE"

    def _evaluate_cashout_rate(self, rate: float, current_mult: float) -> Tuple[float, str]:
        """
        Evaluate cashout rate signal.

        High cashout rate at low multipliers = bullish (many winners cashing)
        Low cashout rate despite rising mult = bearish (players holding = crash risk)
        """
        if rate >= self.CASHIOUT_RATE_CRITICAL and current_mult < 1.5:
            return 0.75, f"CASHOUT_SPIKE_{rate:.1f}/s"
        elif rate >= self.CASHIOUT_RATE_WARNING and current_mult < 1.3:
            return 0.60, f"CASHOUT_HIGH_{rate:.1f}/s"
        return 0.0, "NORMAL"

    def _evaluate_time_risk(self, current_mult: float) -> Tuple[float, str]:
        """
        Evaluate time-in-round risk.

        Crash probability increases with time, but very short rounds are also busts.
        """
        if self.round_start_ms is None:
            return 0.0, "NO_TIME_DATA"

        elapsed_ms = 0
        try:
            import time
            now_ms = time.time() * 1000
            elapsed_ms = now_ms - self.round_start_ms
        except:
            return 0.0, "TIME_ERROR"

        # Guard against absurdly large elapsed times (indicates fake/test data)
        if elapsed_ms > 300000 or elapsed_ms < 0:
            return 0.0, "TIME_ANOMALY"

        elapsed_s = elapsed_ms / 1000.0

        if elapsed_s > 60:
            return 0.70, "LONG_ROUND_RISK"
        elif elapsed_s > 30:
            return 0.50, "MODERATE_TIME"
        elif elapsed_s > 15:
            return 0.30, "EARLY_ROUND"

        return 0.0, "NORMAL"

    def get_round_stats(self) -> dict:
        """Get current round statistics."""
        return {
            "tick_count": len(self.tick_deltas_history),
            "cashout_count": len(self.cashout_timestamps),
            "cashout_rate": self._compute_cashout_rate(),
            "tick_velocity": self._compute_tick_velocity(),
            "tick_acceleration": self._compute_tick_acceleration(),
            "avg_tick_delta": sum(self.tick_deltas_history) / len(self.tick_deltas_history) if self.tick_deltas_history else 0,
            "min_tick_delta": min(self.tick_deltas_history) if self.tick_deltas_history else 0,
        }

    def end_round(self):
        """Called when round ends (crashed or we cashed out)."""
        self.round_active = False