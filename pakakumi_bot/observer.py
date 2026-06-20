#!/usr/bin/env python3
"""
pakakumi_bot/observer.py
-----------------------
Enhanced observer mode.  Connects to Pakakumi, captures every WebSocket
message, and **trains all predictive models** (Online LR, Thompson, MLP)
on every crash — without placing a single real bet.

After ~40 observed crashes all LR targets reach min_samples=40, making
the models ready for live betting with predictive edges.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import msgpack

import config
from browser import BrowserManager
from monitor import GameMonitor
from predictor import Predictor
from online_lr import OnlineLR
from thompson_sampler import ThompsonTargetSampler, TARGET_GRID

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("observer")


class TrainingObserver:
    def __init__(self, monitor: GameMonitor, predictor: Predictor):
        self.monitor = monitor
        self.predictor = predictor
        self._total_rounds = 0

        # Training models — loaded from DB automatically in __init__
        self.online_lr = OnlineLR(targets=TARGET_GRID, min_samples=40)
        self.thompson = ThompsonTargetSampler(targets=TARGET_GRID)

        # Streak tracking for LR features (updated AFTER each round)
        self.consecutive_wins = 0
        self.consecutive_losses = 0

    def on_tick(self, mult: float):
        self.predictor.set_multiplier(mult)
        deltas = self.monitor.get_tick_deltas()
        if deltas:
            self.predictor.record_tick_delta(deltas[-1])

    def on_crash(self, mult: float):
        try:
            # Capture tick deltas BEFORE reset_round clears them
            round_tick_deltas = list(self.predictor.tick_deltas)

            if mult > 0:
                self.predictor.add_crash(mult)

            self.predictor.reset_round()
            analysis = self.predictor.last_market_analysis or {}
            qstate = analysis.get("qstate", {}) or {}

            # Pre-extract features once (shared across all targets)
            crash_history = list(self.predictor.crash_history)
            regime = analysis.get("regime", "neutral")
            regime_conf = analysis.get("regime_confidence", 0.5)
            qs_conf = qstate.get("confidence", 0)
            qs_momentum = qstate.get("momentum", 0)
            qs_coherence = qstate.get("coherence", 0)

            # Train every target in the grid
            for target in TARGET_GRID:
                won = mult >= target

                self.online_lr.record_round(
                    target=target, won=won,
                    crash_history=crash_history,
                    tick_deltas=round_tick_deltas,
                    regime=regime, regime_conf=regime_conf,
                    qs_conf=qs_conf, qs_momentum=qs_momentum,
                    qs_coherence=qs_coherence,
                    consecutive_wins=self.consecutive_wins,
                    consecutive_losses=self.consecutive_losses,
                    balance_ratio=1.0,
                )
                self.thompson.update(target, won)

            # Update streaks for the next round based on best_target
            best_target = analysis.get("best_target", 1.5)
            if mult >= best_target:
                self.consecutive_wins += 1
                self.consecutive_losses = 0
            else:
                self.consecutive_losses += 1
                self.consecutive_wins = 0

            # Train MLP
            self.predictor.record_mlp_round(
                crash_point=mult,
                consecutive_wins=self.consecutive_wins,
                consecutive_losses=self.consecutive_losses,
                balance_ratio=1.0,
            )

            self._total_rounds += 1

            # Print readiness stats every round
            lr_stats = self.online_lr.get_stats()
            lr_ready = sum(1 for s in lr_stats.values() if s.get("ready"))
            lr_total = len(lr_stats)
            ts_post = self.thompson.get_posteriors()
            ts_samples = sum(p.get("samples", 0) for p in ts_post.values())
            mlp_ready = self.predictor.mlp.ready if hasattr(self.predictor.mlp, 'ready') else False
            print(f"[Observer] Rounds: {self._total_rounds} | "
                  f"LR ready: {lr_ready}/{lr_total} | "
                  f"Thompson samples: {ts_samples} | "
                  f"MLP: {'ready' if mlp_ready else 'warming'} | "
                  f"Crash: {mult:.2f}x")

            logger.info("Trained all targets on crash=%.2f (LR ready: %d/%d, TS: %d)",
                        mult, lr_ready, lr_total, ts_samples)

        except Exception as e:
            logger.error("on_crash error: %s", e, exc_info=True)

    def on_round_start(self, round_id: int):
        pass

    def on_ws_message(self, msg_type: str, data: dict):
        pass

    def run(self, browser):
        print("[Observer] Training started. Press Ctrl+C to stop.")
        last_status = time.time()
        ws_idle_count = 0
        while True:
            try:
                # Only use JS WS fallback when Playwright WS has been idle
                if time.time() - self.monitor.last_ws_activity > 15:
                    js_msgs = browser.poll_js_ws()
                    for msg in js_msgs:
                        try:
                            if msg.get("b"):
                                raw = bytes(msg["d"])
                                try:
                                    decoded = msgpack.unpackb(raw, raw=False)
                                    payload = json.dumps(decoded)
                                except Exception:
                                    payload = raw.decode("utf-8", errors="replace")
                            else:
                                payload = msg["d"] if isinstance(msg["d"], str) else str(msg["d"])
                            if payload:
                                self.monitor.handle_ws_message(payload)
                        except Exception as e:
                            logger.debug("JS WS msg parse error: %s", e)

                if time.time() - last_status >= 15:
                    ws_health = self.monitor.check_ws_health()
                    ws_count = len(self.monitor.ws_log)
                    bal = self.monitor.balance
                    last_act = time.time() - self.monitor.last_ws_activity
                    print(f"[Observer] Alive | WS msgs: {ws_count} | "
                          f"WS idle: {last_act:.0f}s | "
                          f"Balance: KES {bal:.0f} | "
                          f"Rounds: {self._total_rounds}")
                    last_status = time.time()
                time.sleep(0.5)
            except KeyboardInterrupt:
                print("[Observer] Stopped by user.")
                break


def main():
    parser = argparse.ArgumentParser(description="Pakakumi Observer — trains models without betting")
    parser.add_argument("--headless", action="store_true", help="Run without visible browser")
    parser.add_argument("--phone", type=str, default=None)
    parser.add_argument("--password", type=str, default=None)
    args = parser.parse_args()

    P = lambda *a, **k: print(*a, **k, flush=True)

    if args.phone and args.password:
        phone = args.phone
        password = args.password
    elif os.environ.get("PAKAKUMI_PHONE") and os.environ.get("PAKAKUMI_PASSWORD"):
        phone = os.environ["PAKAKUMI_PHONE"]
        password = os.environ["PAKAKUMI_PASSWORD"]
    else:
        phone = input("Pakakumi phone number: ").strip()
        password = getpass.getpass("Pakakumi password: ")

    P()
    P("=" * 60)
    P("  PAKAKUMI OBSERVER — Model Training Mode")
    P("  NO REAL BETS WILL BE PLACED")
    P("=" * 60)

    try:
        with BrowserManager(phone, password, headless=args.headless) as browser:
            browser.navigate()

            monitor = GameMonitor(browser.page)
            predictor = Predictor()
            browser.set_ws_handler(monitor.handle_ws_message)

            observer = TrainingObserver(monitor, predictor)
            monitor.on_tick(observer.on_tick)
            monitor.on_crash(observer.on_crash)
            monitor.on_round_start(observer.on_round_start)
            monitor.on_ws_message(observer.on_ws_message)

            def _safe_place_bet(*args, **kwargs):
                logger.critical("BET PREVENTED — observer mode blocks all wagers")
                raise RuntimeError("Betting is disabled in observer mode")

            monitor.place_bet = _safe_place_bet

            P("[*] Logging in...")
            if not browser.login():
                P("[FATAL] Login failed.")
                sys.exit(1)
            P("[*] Login complete.")

            history = monitor.preload_crash_history()
            for c in history:
                predictor.add_crash(c)
            P(f"[*] Preloaded {len(history)} historical crashes")

            P("[*] Loading historical data for model training...")
            history_loaded = predictor.load_full_history(limit=10000)
            if history_loaded > 0:
                P(f"[*] Loaded {history_loaded} historical rounds into models")

            P("[*] Observer started. Press Ctrl+C to stop.")
            # Wait for WS reconnection after login navigation
            P("[*] Waiting for WebSocket connection...")
            for _ in range(60):
                if monitor.ws_message_count > 5:
                    break
                time.sleep(0.5)
            P(f"[*] WS messages received: {monitor.ws_message_count}")
            observer.run(browser)

        P(f"[*] Observer finished. Total rounds observed: {observer._total_rounds}")

    except Exception as e:
        logger.error("Observer fatal error: %s", e, exc_info=True)
        raise


if __name__ == "__main__":
    main()
