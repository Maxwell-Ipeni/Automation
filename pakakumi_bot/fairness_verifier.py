import time
import hash_utils


class VerificationRecord:
    def __init__(self, round_id, server_seed, client_seed, nonce,
                 actual_crash, computed_crash, match):
        self.round_id = round_id
        self.server_seed = server_seed
        self.client_seed = client_seed
        self.nonce = nonce
        self.actual_crash = actual_crash
        self.computed_crash = computed_crash
        self.match = match
        self.timestamp = time.time()


class FairnessVerifier:
    def __init__(self):
        self.history = []
        self.total_verified = 0
        self.total_mismatches = 0
        self.last_round_id = 0

    def verify(self, round_id: int, server_seed: str, client_seed: str,
               nonce: int, actual_crash: float) -> VerificationRecord:
        computed = hash_utils.crash_point_from_seeds(
            server_seed, client_seed, nonce
        )
        match = abs(computed - actual_crash) < 0.01
        record = VerificationRecord(
            round_id, server_seed, client_seed, nonce,
            actual_crash, computed, match
        )
        self.history.append(record)
        self.total_verified += 1
        if not match:
            self.total_mismatches += 1
        self.last_round_id = round_id
        return record

    def mismatch_rate(self) -> float:
        if self.total_verified == 0:
            return 0.0
        return self.total_mismatches / self.total_verified

    def is_platform_suspect(self) -> bool:
        if self.total_verified < 10:
            return False
        return self.mismatch_rate() > 0.05

    def get_summary(self) -> dict:
        return {
            "total_verified": self.total_verified,
            "total_mismatches": self.total_mismatches,
            "mismatch_rate": self.mismatch_rate(),
            "platform_suspect": self.is_platform_suspect(),
            "last_round_id": self.last_round_id,
        }

    def print_status(self):
        summary = self.get_summary()
        status = ""
        if summary["total_verified"] == 0:
            status = "No rounds verified yet"
        elif summary["platform_suspect"]:
            status = "⚠️ MISMATCHES DETECTED — platform may be manipulating results!"
        elif summary["total_mismatches"] > 0:
            status = f"⚠ {summary['total_mismatches']}/{summary['total_verified']} mismatches (low sample)"
        else:
            status = f"✓ All {summary['total_verified']} rounds verified"
        print(f"  Fairness: {status}")


def extract_seeds_from_dom(page) -> dict:
    result = {"server_seed": None, "client_seed": None, "nonce": 0}
    try:
        text = page.locator("body").text_content() or ""
        import re
        ss = re.search(r'server\s*seed[:\s]+([a-f0-9]{64})', text, re.IGNORECASE)
        if ss:
            result["server_seed"] = ss.group(1)
        cs = re.search(r'client\s*seed[:\s]+(\S+)', text, re.IGNORECASE)
        if cs:
            result["client_seed"] = cs.group(1).strip()
        nc = re.search(r'nonce[:\s]+(\d+)', text, re.IGNORECASE)
        if nc:
            result["nonce"] = int(nc.group(1))
    except Exception:
        pass
    return result
