TIERS = [
    {"name": "safe",       "target": 1.20, "p_win": 0.825, "min_score": 40, "min_fusion": 0.0,  "min_qs_conf": 0.0},
    {"name": "normal",     "target": 1.42, "p_win": 0.697, "min_score": 60, "min_fusion": 0.30, "min_qs_conf": 0.30},
    {"name": "aggressive", "target": 1.80, "p_win": 0.550, "min_score": 78, "min_fusion": 0.55, "min_qs_conf": 0.50},
]

DEFAULT_TIER_IDX = 0


class TargetTierManager:
    def __init__(self):
        self.current_idx = DEFAULT_TIER_IDX
        self.consecutive_losses = 0
        self.drawdown = 0.0
        self.session_profit_pct = 0.0
        self.lock_lowered = False

    def update_state(self, consecutive_losses: int, drawdown: float,
                     session_profit_pct: float):
        self.consecutive_losses = consecutive_losses
        self.drawdown = drawdown
        self.session_profit_pct = session_profit_pct

    def on_loss(self):
        self.consecutive_losses += 1

    def on_win(self):
        self.consecutive_losses = 0

    def select(self, score: float, fusion_conf: float,
               qs_conf: float) -> dict:
        idx = self._pick_index(score, fusion_conf, qs_conf)
        self.current_idx = idx
        return TIERS[idx]

    def _pick_index(self, score: float, fusion_conf: float,
                    qs_conf: float) -> int:
        if self.consecutive_losses >= 3:
            return 0
        if self.consecutive_losses >= 2 and score < 75:
            return 0
        if self.drawdown > 0.10:
            return 0
        if self.session_profit_pct > 0.15 and score >= 80:
            return 2

        for idx in range(len(TIERS) - 1, -1, -1):
            t = TIERS[idx]
            if (score >= t["min_score"]
                    and fusion_conf >= t["min_fusion"]
                    and qs_conf >= t["min_qs_conf"]):
                return idx

        return DEFAULT_TIER_IDX

    def get_current_target(self) -> float:
        return TIERS[self.current_idx]["target"]

    def get_current_tier_name(self) -> str:
        return TIERS[self.current_idx]["name"]

    def adjust_threshold(self, tier_idx: int, delta: int):
        if 0 <= tier_idx < len(TIERS):
            current = TIERS[tier_idx]["min_score"]
            new_val = max(20, min(95, current + delta))
            TIERS[tier_idx]["min_score"] = new_val

    def reset_thresholds(self):
        defaults = [
            {"name": "safe",       "target": 1.20, "min_score": 40, "min_fusion": 0.0},
            {"name": "normal",     "target": 1.42, "min_score": 60, "min_fusion": 0.30},
            {"name": "aggressive", "target": 1.80, "min_score": 78, "min_fusion": 0.55},
        ]
        for i, d in enumerate(defaults):
            TIERS[i]["min_score"] = d["min_score"]
            TIERS[i]["min_fusion"] = d["min_fusion"]

    def summary(self) -> dict:
        return {
            "tier": self.get_current_tier_name(),
            "target": self.get_current_target(),
            "tiers": [
                {
                    "name": t["name"],
                    "target": t["target"],
                    "p_win": t["p_win"],
                    "min_score": t["min_score"],
                }
                for t in TIERS
            ],
            "losses": self.consecutive_losses,
            "drawdown": round(self.drawdown, 3),
            "profit_pct": round(self.session_profit_pct, 3),
        }
