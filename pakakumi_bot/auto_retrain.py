import time
import threading
import logging
from datetime import datetime, timedelta
from database import Database
from statistical_model import StatisticalModel
from thompson_sampler import TRAINING_TARGETS

logger = logging.getLogger(__name__)


class AutoRetrainScheduler:
    """
    Automatically retrains the prediction model at regular intervals
    or when sufficient new data is collected.
    """

    def __init__(self, db: Database = None, retrain_interval_hours: int = 24,
                 min_samples_for_retrain: int = 500,
                 quality_threshold: float = 0.8):
        self.db = db or Database()
        self.model = StatisticalModel()
        self.retrain_interval_hours = retrain_interval_hours
        self.min_samples_for_retrain = min_samples_for_retrain
        self.last_retrain_time = None
        self.is_running = False
        self._thread = None
        self.quality_threshold = quality_threshold
        self._previous_model_metrics = {}

        self.current_model_version = None
        self.model_metrics = {}
        self.quality_history: list[dict] = []

    def load_recent_data(self):
        """Load recent crash history from database for training"""
        rounds = self.db.get_recent_rounds(limit=10000)
        for row in rounds:
            self.model.add_crash(row['crash_value'])
        return len(rounds)

    def should_retrain(self) -> bool:
        """Check if model should be retrained"""
        rounds_count = self.db.get_round_count()

        if rounds_count < self.min_samples_for_retrain:
            logger.info(f"Not enough samples: {rounds_count} < {self.min_samples_for_retrain}")
            return False

        if self.last_retrain_time is None:
            return True

        hours_since_retrain = (datetime.now() - self.last_retrain_time).total_seconds() / 3600
        if hours_since_retrain >= self.retrain_interval_hours:
            logger.info(f"Hours since last retrain: {hours_since_retrain:.1f}")
            return True

        return False

    def _load_previous_metrics(self):
        latest = self.db.get_latest_model()
        if latest:
            self._previous_model_metrics = latest
            self.quality_history.append(latest)

    def evaluate_quality(self, new_metrics: dict) -> dict:
        if not self._previous_model_metrics:
            return {"passed": True, "reason": "first_model"}
        warnings = []
        for metric in ["avg_profit_per_round", "accuracy", "win_rate_at_1_20", "win_rate_at_1_42"]:
            old_val = self._previous_model_metrics.get(metric, 0)
            new_val = new_metrics.get(metric, 0)
            if old_val > 0 and new_val < old_val * self.quality_threshold:
                warnings.append(f"{metric}: {old_val:.4f} -> {new_val:.4f}")
        if warnings:
            logger.warning(f"Model quality regression detected: {'; '.join(warnings)}")
        return {"passed": len(warnings) == 0, "warnings": warnings}

    def train_model(self) -> dict:
        """Train the statistical model on recent data"""
        start_time = time.time()

        rounds_loaded = self.load_recent_data()
        if rounds_loaded < self.min_samples_for_retrain:
            return {"success": False, "reason": "insufficient_data", "samples": rounds_loaded}

        targets = TRAINING_TARGETS
        results = {}

        for target in targets:
            wins = sum(1 for c in list(self.model.crash_history) if c >= target)
            total = len(self.model.crash_history)
            p_win = wins / total if total > 0 else 0

            expected_p = 0.99 / target if target > 1 else 0.5
            edge = p_win - expected_p

            b = target - 1
            ev = p_win * b - (1 - p_win)

            results[target] = {
                "p_win": p_win,
                "expected_p": expected_p,
                "edge": edge,
                "ev": ev,
                "wins": wins,
                "total": total
            }

        training_time = time.time() - start_time

        model_data = {
            "version": f"v_{int(time.time())}",
            "description": f"Statistical model trained on {rounds_loaded} rounds",
            "training_rounds": rounds_loaded,
            "accuracy": sum(1 for r in results.values() if r["edge"] > 0) / len(results),
            "win_rate_at_1_20": results[1.20]["p_win"] if 1.20 in results else 0,
            "win_rate_at_1_42": results[1.42]["p_win"] if 1.42 in results else 0,
            "win_rate_at_1_80": results[1.80]["p_win"] if 1.80 in results else 0,
            "avg_profit_per_round": sum(r["ev"] for r in results.values()) / len(results),
            "feature_names": [],
            "hyperparameters": {
                "retrain_interval_hours": self.retrain_interval_hours,
                "min_samples": self.min_samples_for_retrain
            }
        }

        self._load_previous_metrics()
        quality = self.evaluate_quality(model_data)
        model_data["quality_check"] = quality
        if not quality["passed"]:
            logger.warning(f"Model quality declined but saving for tracking: {quality['warnings']}")

        self.db.save_model_version(model_data)
        self.last_retrain_time = datetime.now()
        self.current_model_version = model_data["version"]
        self.model_metrics = model_data

        logger.info(f"Model trained: {model_data['version']} | "
                    f"Samples: {rounds_loaded} | "
                    f"1.20x WR: {model_data['win_rate_at_1_20']:.1%} | "
                    f"1.42x WR: {model_data['win_rate_at_1_42']:.1%} | "
                    f"Time: {training_time:.1f}s"
                    f"{' | QUALITY WARN' if not quality['passed'] else ''}")

        return model_data

    def run_retrain_if_needed(self) -> dict:
        """Check and run retrain if needed"""
        if self.should_retrain():
            return self.train_model()
        return {"success": False, "reason": "not_needed"}

    def start_background_scheduler(self, check_interval_seconds: int = 3600):
        """Start background thread that checks for retrain opportunity"""
        if self.is_running:
            logger.warning("Scheduler already running")
            return

        self.is_running = True

        def _scheduler_loop():
            logger.info("Auto-retrain scheduler started")
            while self.is_running:
                try:
                    result = self.run_retrain_if_needed()
                    if result.get("success"):
                        logger.info(f"Auto-retrain completed: {result['version']}")
                except Exception as e:
                    logger.error(f"Auto-retrain error: {e}")

                time.sleep(check_interval_seconds)

        self._thread = threading.Thread(target=_scheduler_loop, daemon=True)
        self._thread.start()
        logger.info(f"Scheduler thread started (check interval: {check_interval_seconds}s)")

    def stop(self):
        """Stop the background scheduler"""
        self.is_running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Auto-retrain scheduler stopped")

    def get_model_status(self) -> dict:
        """Get current model status"""
        latest_model = self.db.get_latest_model()
        rounds_count = self.db.get_round_count()

        return {
            "current_version": latest_model.get("version") if latest_model else None,
            "last_trained": latest_model.get("created_at") if latest_model else None,
            "total_rounds": rounds_count,
            "samples_needed": max(0, self.min_samples_for_retrain - rounds_count),
            "should_retrain": self.should_retrain(),
            "next_retrain_in_hours": (
                self.retrain_interval_hours -
                (datetime.now() - self.last_retrain_time).total_seconds() / 3600
                if self.last_retrain_time else 0
            ),
            "is_running": self.is_running,
            "model_metrics": self.model_metrics
        }


scheduler = AutoRetrainScheduler()