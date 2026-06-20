"""
Concurrent model training queue.
Thread-safe bridge between WebSocket callbacks (on_crash) and background
model training. Prevents model updates from blocking the betting loop.
"""
import threading
import queue
import logging

logger = logging.getLogger(__name__)


class CrashUpdateQueue:
    """
    Thread-safe queue for crash value updates.
    on_crash() pushes → training thread pops and updates all models.
    """
    def __init__(self, maxsize: int = 1000):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._training_active = threading.Event()

    def push(self, crash: float):
        """Called from on_crash() callback — never blocks the callback."""
        try:
            self._q.put_nowait((crash,))
        except queue.Full:
            logger.warning("Crash queue full — dropping update")

    def get(self, timeout: float = 1.0) -> float:
        """Blocking get for training thread."""
        try:
            item = self._q.get(timeout=timeout)
            return item[0]
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()

    def is_stopping(self) -> bool:
        return self._stop.is_set()

    def size(self) -> int:
        return self._q.qsize()

    def has_pending(self) -> bool:
        return not self._q.empty()


def model_training_loop(crash_q: CrashUpdateQueue, strategy, predictor):
    """
    Background thread: waits for crashes from queue, updates all models.
    Runs continuously without blocking the main betting loop.
    """
    logger.info("Model training thread started")

    while not crash_q.is_stopping():
        crash = crash_q.get(timeout=1.0)

        if crash is None:
            continue

        if crash <= 0:
            continue

        crash_q._training_active.set()

        try:
            # Update AdaptiveTarget only — quant SGD + trend indicators.
            # online_lr and thompson_sampler are updated SYNCHRONOUSLY
            # in _record_result() to keep target selection current.
            # model_training_loop is non-blocking so bet loop is never stalled.
            strategy.adaptive_target.add_crash(crash)
            strategy.adaptive_target.update(crash)

        except Exception as e:
            logger.error(f"Training loop error: {e}")

        finally:
            crash_q._training_active.clear()

    logger.info("Model training thread stopped")