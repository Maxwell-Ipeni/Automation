#!/usr/bin/env python3
"""
Pakakumi Selenium Bot — improved version.

Usage:
    python main.py                    # prompts for phone/password
    python main.py --headless         # no visible browser
    python main.py --phone 07XX       # CLI args (password still prompted if omitted)

Improvements over the original:
  1. Robust CSS selectors (no brittle absolute XPaths)
  2. Kelly Criterion bet sizing (no martingale)
  3. Thompson Sampler + empirical prediction
  4. SQLite persistence (rounds, bets, sessions)
  5. Structured logging to file + console
  6. Session management (profit target, stop-loss, time limit)
  7. Auto-driver management via webdriver-manager
  8. Clean module separation (browser, predictor, strategy, database)
"""

import argparse
import getpass
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone

import config
from browser import BrowserManager
from predictor import CrashPredictor
from strategy import Strategy
from database import Database

logger = logging.getLogger("main")


def setup_logging():
    log_file = config.LOG_DIR / f"pakakumi_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)
    return log_file


def p(*args, **kw):
    """Print helper that flushes immediately."""
    print(*args, **kw, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Pakakumi Selenium Bot")
    parser.add_argument("--headless", action="store_true", help="Run without visible browser")
    parser.add_argument("--phone", type=str, default=None)
    parser.add_argument("--password", type=str, default=None)
    parser.add_argument("--training", action="store_true", help="Observe only, no real bets")
    args = parser.parse_args()

    log_file = setup_logging()

    phone = args.phone
    password = args.password
    if not phone:
        phone = input("Pakakumi phone number: ").strip()
    if not password:
        password = getpass.getpass("Pakakumi password: ")

    db = Database()
    predictor = CrashPredictor()
    strategy = Strategy(predictor, config.STARTING_BALANCE)

    if not args.training:
        print("\n*** LIVE MODE — REAL MONEY BETS WILL BE PLACED ***")
        confirm = input("Type 'YES' to confirm: ").strip()
        if confirm != "YES":
            print("Aborted. Use --training for safe mode.")
            sys.exit(0)

    p()
    p("=" * 60)
    p("  PAKAKUMI SELENIUM BOT")
    if args.training:
        p("  MODE: Training (no real bets)")
    p("=" * 60)

    # --- Preload history ---
    p("[*] Loading historical data from DB...")
    crashes = db.get_recent_crashes(200)

    saved_state = db.load_model_state()
    if "predictor" in saved_state:
        p("[*] Restoring model state from DB...")
        predictor.load_state(saved_state["predictor"])
        for c in crashes:
            predictor.add_crash(c)
        p(f"[*] Loaded {len(crashes)} crashes + restored model "
          f"(thompson_total={predictor.thompson._total}, "
          f"model_updates={sum(m.updates for m in predictor._models.values())})")
    else:
        for c in crashes:
            predictor.add_crash(c)
        for c in crashes:
            predictor.record_all_targets(c)
        p(f"[*] Loaded {len(crashes)} crashes, trained models from scratch "
          f"(thompson_total={predictor.thompson._total})")

    # --- Log in ---
    with BrowserManager(headless=args.headless) as browser:
        browser.start()

        if not browser.login(phone, password):
            p("[FATAL] Login failed")
            sys.exit(1)

        bal = browser.get_balance()
        if bal > 0:
            strategy.balance = bal
            strategy.session_start_balance = bal
        p(f"[*] Balance: KES {strategy.balance:.2f}")

        # Start first session
        session_id = db.start_session(strategy.balance)
        strategy.session_id = session_id
        strategy.start_session()
        p(f"[*] Session started (ID: {session_id})")

        # Warmup: collect crashes until predictor is ready.
        # If DB preloaded enough (20+), skip study entirely.
        if len(predictor.crash_history) >= 20:
            study_needed = 0
            study_collected = len(predictor.crash_history)
            p(f"[*] Study phase skipped — {study_collected} crashes preloaded from DB")
        else:
            study_needed = max(5, 20 - len(predictor.crash_history))
            study_collected = 0
            if study_needed > 0:
                p(f"[*] Collecting {study_needed} crashes before betting...")

        p("[*] Ctrl+C to stop\n")

        _last_model_save = time.time()
        _model_save_interval = 120

        # Track last observed crash and last printed prediction for throttle
        _last_crash_seen = 0.0
        _last_print_key = None
        _last_print_time = 0.0

        # Training accuracy tracking
        _tr_wins = 0
        _tr_losses = 0
        _tr_total = 0
        _tr_by_target = {}
        _pending_eval_target = None
        _pending_eval_ev = None

        # --- Main loop ---
        try:
            while True:
                # --- Observe new crashes (always) ---
                latest = browser.scrape_latest_crash()
                if latest > 0 and abs(latest - _last_crash_seen) > 0.001:
                    _last_crash_seen = latest

                    # If we have an active bet, resolve it
                    if strategy.active_bet is not None:
                        r_id, amount, target, _ = strategy.active_bet
                        if latest >= target:
                            profit = amount * (target - 1)
                            strategy.record_win(r_id, amount, target, latest, profit)
                            db.save_bet(amount, target, r_id, latest, "win", profit, strategy.balance)
                        else:
                            strategy.record_loss(r_id, amount, target, latest)
                            db.save_bet(amount, target, r_id, latest, "loss", -amount, strategy.balance)
                        strategy.active_bet = None
                        db.save_round(latest, r_id)
                        # Sync balance from website after round resolves
                        bal = browser.get_balance()
                        if bal > 0:
                            strategy.balance = bal
                    else:
                        # No active bet — observe crash and train ALL targets
                        db.save_round(latest)
                        predictor.record_all_targets(latest)
                        now_ms = time.time()
                        if now_ms - _last_model_save >= _model_save_interval:
                            db.save_model_state({"predictor": predictor.save_state()})
                            _last_model_save = now_ms
                        if args.training:
                            # Print accuracy check for training predictions
                            if _pending_eval_target is not None and _pending_eval_target > 0:
                                _tr_total += 1
                                won = latest >= _pending_eval_target
                                if won:
                                    _tr_wins += 1
                                else:
                                    _tr_losses += 1
                                tgt_key = round(_pending_eval_target, 2)
                                if tgt_key not in _tr_by_target:
                                    _tr_by_target[tgt_key] = {"w": 0, "l": 0, "n": 0}
                                _tr_by_target[tgt_key]["n"] += 1
                                _tr_by_target[tgt_key]["w" if won else "l"] += 1
                                outcome = "WIN" if won else "LOSS"
                                p(f"  >> crash={latest:.2f}x  predicted={_pending_eval_target:.2f}x  "
                                  f"{outcome}  EV={_pending_eval_ev:+.2%}")
                                _pending_eval_target = None
                                _pending_eval_ev = None
                            tr_acc = _tr_wins / max(_tr_total, 1) * 100
                            p(f"  [OBSERVE] crash={latest:.2f}x  "
                              f"(acc: {_tr_wins}/{_tr_total}={tr_acc:.0f}%  "
                              f"hist: {len(predictor.crash_history)}, "
                              f"tp: {predictor.thompson._total})")

                            now_ms = time.time()
                            if now_ms - _last_model_save >= _model_save_interval:
                                db.save_model_state({"predictor": predictor.save_state()})
                                _last_model_save = now_ms

                # Safety timeout for active bets
                if strategy.active_bet is not None:
                    if time.time() - getattr(browser, '_bet_placed_at', 0) > config.BET_TIMEOUT:
                        r_id, amount, target, _ = strategy.active_bet
                        p(f"  [TIMEOUT] Resolving bet as loss")
                        strategy.record_loss(r_id, amount, target, 0)
                        db.save_bet(amount, target, r_id, None, "loss", -amount, strategy.balance)
                        db.save_round(0, r_id, notes="timeout")
                        strategy.active_bet = None
                        _last_crash_seen = 0.0
                    time.sleep(0.3 if not args.training else 2.0)
                    continue

                # Read balance
                bal = browser.get_balance()
                if bal > 0:
                    strategy.balance = bal

                # Check session limits
                reason = strategy.check_session_limits()
                if reason:
                    db.end_session(
                        session_id, strategy.balance,
                        strategy.rounds_played, strategy.wins, strategy.losses,
                        reason,
                    )
                    stats = strategy.get_stats()
                    p(f"\n  [SESSION] {reason}")
                    p(f"  Result: {stats['wins']}W/{stats['losses']}L | "
                      f"P/L: KES {stats['profit']:+.2f} ({stats['profit_pct']:+.1f}%)")

                    strategy.balance = strategy.balance  # keep compounding — no reset
                    session_id = db.start_session(strategy.balance)
                    strategy.session_id = session_id
                    strategy.start_session()
                    p(f"  [SESSION] New session (ID: {session_id}, bal: KES {strategy.balance:.2f})\n")

                # --- Collect study crashes ---
                if study_collected < study_needed:
                    # Bulk-load all visible crashes from the history list
                    bulk = browser.scrape_crash_history(study_needed)
                    new_count = 0
                    for c in bulk:
                        if c not in predictor.crash_history:
                            predictor.add_crash(c)
                            db.save_round(c)
                            new_count += 1
                    if new_count > 0:
                        study_collected = len(predictor.crash_history)
                        p(f"  Study: {study_collected} crashes loaded ({new_count} new)")

                    if study_collected < study_needed:
                        # Poll for new individual crashes
                        crash = browser.scrape_latest_crash()
                        if crash > 0 and crash not in predictor.crash_history:
                            predictor.add_crash(crash)
                            db.save_round(crash)
                            study_collected = len(predictor.crash_history)
                            p(f"  Study {study_collected}/{study_needed}: {crash:.2f}x")
                        time.sleep(3)
                    continue

                # --- Wait for betting to open ---
                if not browser.is_bet_open():
                    time.sleep(0.3)
                    continue

                # --- Evaluate and place bet ---
                action, amount, target = strategy.evaluate()
                pred = strategy._last_prediction
                ev = pred.get('ev', 0)
                target_val = pred.get('target', 0)
                qp = pred.get('quant_prob', 0)
                tp = pred.get('thompson_prob', 0)
                thp = pred.get('theoretical_prob', 0)
                mc = pred.get('model_confidence', 0)
                mu = pred.get('model_updates', 0)

                # Throttle training prints — only when prediction changes meaningfully
                _should_print = False
                if args.training:
                    print_key = (round(ev, 4), round(target_val, 2), round(qp, 4),
                                 round(tp, 4), round(mu))
                    now = time.time()
                    if print_key != _last_print_key or now - _last_print_time >= 15.0:
                        _last_print_key = print_key
                        _last_print_time = now
                        _should_print = True

                if action == "BET":
                    if args.training:
                        _pending_eval_target = target_val
                        _pending_eval_ev = ev
                        if _should_print:
                            samples = pred.get('samples', 0)
                            p(f"  [TRAINING] Would bet KES {int(amount):,} @ {target_val:.2f}x  "
                              f"(EV={ev:+.2%}, qp={qp:.1%}, tp={tp:.1%}, theo={thp:.1%}, "
                              f"mc={mc:.2f}, up={mu}, acc={pred.get('rolling_accuracy', 0):.1%}, "
                              f"vol={pred.get('volatility_regime', '?')}, cap={pred.get('vol_cap', 0):.1f}x)")
                        time.sleep(8)
                        continue

                    success = browser.place_bet(amount, target)
                    if success:
                        r_id = browser.round_count
                        strategy.active_bet = (r_id, amount, target, target)
                        browser._bet_placed_at = time.time()
                        p(f"  [BET] R{r_id}: KES {int(amount):,} @ {target:.2f}x  "
                          f"(EV={ev:+.2%}, qp={qp:.1%}, tp={tp:.1%}, mc={mc:.2f}, up={mu}, "
                          f"acc={pred.get('rolling_accuracy', 0):.1%}, vol={pred.get('volatility_regime', '?')})")
                        stats = strategy.get_stats()
                        p(f"  Stats: {stats['wins']}W/{stats['losses']}L | "
                          f"Bal: KES {stats['balance']:.2f}")
                    else:
                        p("  [!] Bet placement failed, retrying...")
                        time.sleep(1)
                else:
                    if args.training:
                        _pending_eval_target = target_val
                        _pending_eval_ev = ev
                        if _should_print:
                            samples = pred.get('samples', 0)
                            p(f"  [SKIP] target={target_val:.2f}x EV={ev:+.2%}  "
                              f"(qp={qp:.1%} tp={tp:.1%} theo={thp:.1%} "
                              f"mc={mc:.2f} up={mu} samples={samples})")
                    time.sleep(8.0 if args.training else 0.5)

        except KeyboardInterrupt:
            p("\n[*] Stopping...")
            p("[*] Saving model state...")
            db.save_model_state({"predictor": predictor.save_state()})
            p("[*] Model state saved.")

        # --- Final summary ---
        stats = strategy.get_stats()
        tr_acc = _tr_wins / max(_tr_total, 1) * 100
        p(f"\n{'=' * 60}")
        p(f"  SUMMARY")
        p(f"{'=' * 60}")
        p(f"  Balance:  KES {stats['balance']:.2f}")
        p(f"  Rounds:   {stats['rounds']}")
        p(f"  W/L:      {stats['wins']}W / {stats['losses']}L")
        p(f"  Win rate: {stats['win_rate']}%")
        p(f"  P/L:      KES {stats['profit']:+}")
        if _tr_total > 0:
            p(f"  Training prediction accuracy: {_tr_wins}/{_tr_total} = {tr_acc:.1f}%")
            for tgt, d in sorted(_tr_by_target.items()):
                tacc = d["w"] / max(d["n"], 1) * 100
                p(f"    {tgt:.2f}x: {d['w']}W/{d['l']}L = {tacc:.0f}% ({d['n']} preds)")
        p(f"  Log:      {log_file}")
        p(f"{'=' * 60}\n")

        db.end_session(session_id, strategy.balance,
                       strategy.rounds_played, strategy.wins, strategy.losses,
                       "user_stop")


if __name__ == "__main__":
    main()
