import hmac
import hashlib
import math

E = float(2 ** 52)
E_INT = 2 ** 52
MAX_52 = 2 ** 52


def compute_hmac_hash(server_seed: str, client_seed: str, nonce: int) -> str:
    message = f"{client_seed}:{nonce}"
    return hmac.new(
        server_seed.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def divisible_by(hash_hex: str, mod: int) -> bool:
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
        1.00 if divisible_by(hash_hex[:8], 101) else
        math.floor((100.0 * E - int(hash_hex[:13], 16)) / (E - int(hash_hex[:13], 16))) / 100.0
    ),
}

FORMULAS[FORMULA_BUSTABIT_V2] = {
    "name": "Bustabit v2 (99/(1-r) style)",
    "hmac": True,
    "mod": 101,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex[:8], 101) else
        math.floor(99.0 / (1.0 - int(hash_hex[:13], 16) / E)) / 100.0
    ),
}

FORMULAS[FORMULA_STAKE] = {
    "name": "Stake (2^32 / (int+1) * 0.99)",
    "hmac": True,
    "mod": None,
    "bits": 32,
    "fn": lambda hash_hex: max(1.00, math.floor(
        (2**32 / (int(hash_hex[:8], 16) + 1)) * 0.99 * 100
    ) / 100.0),
}

FORMULAS[FORMULA_ROOBET] = {
    "name": "Roobet (mod 20, 52-bit)",
    "hmac": False,
    "mod": 20,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex, 20) else
        math.floor((100.0 * E - int(hash_hex[:13], 16)) / (E - int(hash_hex[:13], 16))) / 100.0
    ),
}

FORMULAS[FORMULA_GENERIC_52] = {
    "name": "Generic 52-bit (mod 101, no HMAC)",
    "hmac": False,
    "mod": 101,
    "bits": 52,
    "fn": lambda hash_hex: (
        1.00 if divisible_by(hash_hex[:8], 101) else
        math.floor((100.0 * E - int(hash_hex[:13], 16)) / (E - int(hash_hex[:13], 16))) / 100.0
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
    if target <= 1.0:
        return 1.0
    return 0.99 / target


def kelly_fraction(target: float) -> float:
    p = theoretical_win_probability(target)
    q = 1.0 - p
    b = target - 1.0
    if b <= 0:
        return 0.0
    f = (p * b - q) / b
    return max(0.0, f)


def streak_probability(target: float, n_losses: int) -> float:
    q = 1.0 - theoretical_win_probability(target)
    return q ** n_losses


def expected_max_consecutive_losses(target: float, n_rounds: int) -> float:
    q = 1.0 - theoretical_win_probability(target)
    if q >= 1:
        return float("inf")
    return math.log(n_rounds * (1 - q), 1 / q) if q < 1 else float("inf")


def win_probability_with_bayesian_update(target: float, prior_wins: int,
                                          prior_losses: int) -> float:
    prior_p = theoretical_win_probability(target)
    prior_n = max(prior_wins + prior_losses, 1)
    prior_weight = prior_n * 0.1
    adjusted_wins = prior_weight * prior_p + prior_wins
    adjusted_total = prior_weight + prior_wins + prior_losses
    return adjusted_wins / adjusted_total if adjusted_total > 0 else prior_p
