import json
import os
import time
import logging
from collections import deque
import config

logger = logging.getLogger(__name__)


class AutoTuner:
    def __init__(self):
        self.filepath = config.AUTO_TUNE_FILE
        self.rounds = deque(maxlen=500)
        self.evaluation_interval = 20
        self.last_evaluation = 0
        self.adjustments_made = 0
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath) as f:
                    data = json.load(f)
                    self.rounds = deque(data.get("rounds", []), maxlen=500)
                    self.adjustments_made = data.get("adjustments", 0)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", self.filepath, exc)

    def _save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump({
                    "rounds": list(self.rounds),
                    "adjustments": self.adjustments_made,
                    "timestamp": time.time(),
                }, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to save %s: %s", self.filepath, exc)

    def record_round(self, win: bool, target: float, crash: float,
                     balance: float, score: int):
        self.rounds.append({
            "win": win,
            "target": target,
            "crash": crash,
            "balance": balance,
            "score": score,
        })
        self._save()

    def evaluate(self, params: dict = None) -> dict:
        if len(self.rounds) < self.evaluation_interval:
            return {"adjust": False, "reason": f"Need {self.evaluation_interval} rounds"}
        elapsed = len(self.rounds)
        if elapsed - self.last_evaluation < self.evaluation_interval:
            return {"adjust": False, "reason": "Not enough rounds since last eval"}

        recent = list(self.rounds)[-self.evaluation_interval:]
        wins = sum(1 for r in recent if r["win"])
        total = len(recent)
        wr = wins / total if total > 0 else 0
        avg_target = sum(r["target"] for r in recent if r["target"] > 0) / max(
            sum(1 for r in recent if r["target"] > 0), 1
        )
        expected_wr = 0.99 / avg_target if avg_target > 0 else 0.7
        gap = wr - expected_wr

        recommendations = {}
        reason = ""

        if gap < -0.25:
            recommendations["tighten_entry"] = True
            recommendations["score_delta"] = 5
            recommendations["tier_delta"] = -1
            reason = f"WR {wr:.1%} << expected {expected_wr:.1%}, tightening"
        elif gap < -0.15:
            recommendations["tighten_entry"] = True
            recommendations["score_delta"] = 2
            recommendations["tier_delta"] = 0
            reason = f"WR {wr:.1%} < {expected_wr:.1%}, slight tighten"
        elif gap > 0.08:
            # Much more aggressive: lower threshold from 0.10 to 0.05 to relax faster
            recommendations["relax_entry"] = True
            recommendations["score_delta"] = -3
            recommendations["tier_delta"] = 1
            reason = f"WR {wr:.1%} >> expected, can loosen"
        else:
            return {"adjust": False, "reason": f"WR {wr:.1%} within range"}

        self.adjustments_made += 1
        self.last_evaluation = elapsed
        self._save()

        return {
            "adjust": True,
            "reason": reason,
            "actual_wr": round(wr, 4),
            "expected_wr": round(expected_wr, 4),
            "gap": round(gap, 4),
            "recommendations": recommendations,
        }

    def get_stats(self) -> dict:
        data = list(self.rounds)
        if not data:
            return {}
        wins = sum(1 for r in data if r["win"])
        total = len(data)
        return {
            "total_rounds": total,
            "wins": wins,
            "losses": total - wins,
            "win_rate": round(wins / total, 4) if total > 0 else 0,
            "avg_risk_score": round(
                sum(r["score"] for r in data) / total, 1
            ) if total > 0 else 0,
            "adjustments": self.adjustments_made,
        }
