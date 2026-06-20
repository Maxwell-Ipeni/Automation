import hmac
import hashlib
import math

E = float(2 ** 52)
E_INT = 2 ** 52
MAX_52 = 2 ** 52


def _safe_bustabit_crash(hash_hex: str) -> float:
    """Bustabit v1/v2 crash formula with division-by-zero guard."""
    try:
        prefix = int(hash_hex[:13], 16)
        denom = E - prefix
        if denom == 0:
            return 1.00
        result = math.floor((100.0 * E - prefix) / denom) / 100.0
        return max(1.00, result)
    except (ValueError, ZeroDivisionError):
        return 1.00


def _safe_bustabit_v2_crash(hash_hex: str) -> float:
    """Bustabit v2 crash formula with division-by-zero guard."""
    try:
        prefix = int(hash_hex[:13], 16)
        denom = 1.0 - prefix / E
        if denom <= 0:
            return 1.00
        result = math.floor(99.0 / denom) / 100.0
        return max(1.00, result)
    except (ValueError, ZeroDivisionError):
        return 1.00


def _safe_stake_crash(hash_hex: str) -> float:
    """Stake crash formula with overflow guard."""
    try:
        raw = int(hash_hex[:8], 16)
        divisor = raw + 1
        if divisor == 0:
            return 1.00
        val = (2**32 / divisor) * 0.99 * 100
        return max(1.00, math.floor(val) / 100.0)
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1.00


def compute_hmac_hash(server_seed: str, client_seed: str, nonce: int) -> str:
    message = f"{client_seed}:{nonce}"
    return hmac.new(
        server_seed.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def divisible_by(hash_hex: str, mod: int) -> bool:
    if not hash_hex or mod <= 0:
        return False
    val = 0
    o = len(hash_hex) % 4
    for i in range(o - 4 if o > 0 else 0, len(hash_hex), 4):
        val = ((val << 16) + int(hash_hex[i:i+4], 16)) % mod
    return val == 0


FORMULA_BUSTABIT_V1 = "bustabit_v1"
FORMULA_BUSTABIT_V2 = "bustabit_v2"
FORMULA_STAKE = "stake"
FORMULA_ROOBET = "roobet"
FORMULA_AVIATOR = "aviator"
FORMULA_BCGAME = "bcgame"
FORMULA_GENERIC_52 = "generic_52"


FORMULAS = {}

FORMULAS[FORMULA_BUSTABIT_V1] = {
    "name": "Bustabit v1 (HMAC-SHA256, %101, 52-bit floor)",
    "hmac": True,
    "mod": 101,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex[:8], 101) else _safe_bustabit_crash(hash_hex)
    ),
}

FORMULAS[FORMULA_BUSTABIT_V2] = {
    "name": "Bustabit v2 (99/(1-r) style)",
    "hmac": True,
    "mod": 101,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex[:8], 101) else _safe_bustabit_v2_crash(hash_hex)
    ),
}

FORMULAS[FORMULA_STAKE] = {
    "name": "Stake (2^32 / (int+1) * 0.99)",
    "hmac": True,
    "mod": None,
    "bits": 32,
    "fn": lambda hash_hex: _safe_stake_crash(hash_hex),
}

FORMULAS[FORMULA_ROOBET] = {
    "name": "Roobet (mod 20, 52-bit)",
    "hmac": False,
    "mod": 20,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex, 20) else _safe_bustabit_crash(hash_hex)
    ),
}

FORMULAS[FORMULA_GENERIC_52] = {
    "name": "Generic 52-bit (mod 101, no HMAC)",
    "hmac": False,
    "mod": 101,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex[:8], 101) else _safe_bustabit_crash(hash_hex)
    ),
}


class CrashFormulaRegistry:
    def __init__(self):
        self.identified = None
        self.confidence = 0.0
        self.trial_results = {}

    def identify(self, server_seed: str, client_seed: str, nonce: int,
                 actual_crash: float) -> str:
        hash_hex = compute_hmac_hash(server_seed, client_seed, nonce)
        best_match = None
        best_diff = float("inf")

        for name, formula in FORMULAS.items():
            if not formula["hmac"]:
                continue
            try:
                computed = formula["fn"](hash_hex)
                diff = abs(computed - actual_crash)
                self.trial_results[name] = {"computed": computed, "diff": diff}
                if diff < best_diff:
                    best_diff = diff
                    best_match = name
            except Exception:
                continue

        self.identified = best_match
        self.confidence = max(0, 1.0 - best_diff * 10) if best_match else 0
        return best_match

    def crash_point(self, server_seed: str, client_seed: str, nonce: int) -> float:
        hash_hex = compute_hmac_hash(server_seed, client_seed, nonce)

        if self.identified and self.identified in FORMULAS:
            try:
                return FORMULAS[self.identified]["fn"](hash_hex)
            except Exception:
                pass
        return FORMULAS[FORMULA_BUSTABIT_V1]["fn"](hash_hex)

    def crash_point_from_hash(self, hash_hex: str) -> float:
        return FORMULAS[FORMULA_BUSTABIT_V1]["fn"](hash_hex)


registry = CrashFormulaRegistry()


def crash_point_from_seeds(server_seed, client_seed, nonce):
    return registry.crash_point(server_seed, client_seed, nonce)


def crash_point_from_hash(hash_hex):
    return registry.crash_point_from_hash(hash_hex)


def theoretical_win_probability(target: float) -> float:
    """
    True probability P(crash >= target) without house edge.
    For a provably fair crash game, this is 1/target (for t >= 1).
    """
    if target <= 1.0:
        return 1.0
    return 1.0 / target


def betting_win_probability(target: float) -> float:
    """
    Effective probability including house edge.
    This is what the player faces when betting.
    """
    if target <= 1.0:
        return 1.0
    return 0.99 / target


def kelly_fraction(target: float) -> float:
    """
    Optimal Kelly bet fraction.
    Uses betting probability (0.99/t) and ADJUSTED odds (with house edge).
    """
    p = betting_win_probability(target)  # 0.99/t (player's actual probability)
    q = 1.0 - p
    net_b = 0.99 * target - 1.0
    if net_b <= 0:
        return 0.0
    f = (p * net_b - q) / net_b
    return max(0.0, f)


def streak_probability(target: float, n_losses: int) -> float:
    """Probability of n consecutive losses when betting at target."""
    q = 1.0 - betting_win_probability(target)
    return q ** n_losses


def expected_max_consecutive_losses(target: float, n_rounds: int) -> float:
    """Expected maximum consecutive losses in n rounds."""
    q = 1.0 - betting_win_probability(target)
    if q >= 1:
        return float("inf")
    if q <= 0.0001:
        return 0.0
    return math.log(n_rounds * (1 - q), 1 / q)


def win_probability_with_bayesian_update(target: float, prior_wins: int,
                                          prior_losses: int) -> float:
    """Bayesian posterior win probability with flat prior."""
    prior_p = theoretical_win_probability(target)
    prior_n = max(prior_wins + prior_losses, 1)
    prior_weight = prior_n * 0.1
    adjusted_wins = prior_weight * prior_p + prior_wins
    adjusted_total = prior_weight + prior_wins + prior_losses
    return adjusted_wins / adjusted_total if adjusted_total > 0 else prior_p
