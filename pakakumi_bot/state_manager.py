import json
import os
import time
import logging
import config

logger = logging.getLogger(__name__)


class SessionState:
    def __init__(self):
        self.filepath = config.STATE_FILE
        self.data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath) as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning("Failed to load state %s: %s", self.filepath, exc)
        return {
            "daily": {"date": "", "total_bets": 0, "total_loss": 0.0},
            "last_session": {},
        }

    def _save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.data, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to save state: %s", exc)

    def check_daily_limits(self) -> bool:
        return True

    def record_bet_result(self, profit: float):
        pass

    def save_session(self, stats: dict):
        self.data["last_session"] = {
            "timestamp": time.time(),
            "balance": stats.get("balance", 0),
            "profit": stats.get("profit", 0),
            "wins": stats.get("wins", 0),
            "losses": stats.get("losses", 0),
            "win_rate": stats.get("win_rate", 0),
        }
        self._save()

    def get_last_session(self) -> dict:
        return self.data.get("last_session", {})
