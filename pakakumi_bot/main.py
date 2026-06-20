import time
import sys
import os
import argparse
import logging
import getpass
import threading
from logging.handlers import RotatingFileHandler

from browser import BrowserManager
from monitor import GameMonitor
from predictor import Predictor
from game_types import Action
from strategy import Strategy
from state_manager import SessionState
from midround_cashout import MidRoundCashoutEngine
from fairness_verifier import FairnessVerifier
from simulated_annealing import QuantumAnnealingOptimizer
from auto_tuner import AutoTuner
from thompson_sampler import TARGET_GRID
from crash_queue import CrashUpdateQueue, model_training_loop
import config
P = lambda *a, **k: print(*a, **k, flush=True)


def setup_logging():
    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_file = os.path.join(
        config.LOG_DIR,
        f"pakakumi_{time.strftime('%Y%m%d_%H%M%S')}.log",
    )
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


def main():
    parser = argparse.ArgumentParser(description="Pakakumi Bot v4")
    parser.add_argument("--headless", action="store_true", help="Run without visible browser")
    parser.add_argument("--phone", type=str, default=None)
    parser.add_argument("--password", type=str, default=None)
    parser.add_argument("--training-only", action="store_true", help="Train models without placing real bets")
    parser.add_argument("--paper-trade", action="store_true",
                        help="Place simulated bets with real predictions to test accuracy")
    args = parser.parse_args()

    log_file = setup_logging()
    logger = logging.getLogger("main")

    if args.phone and args.password:
        phone = args.phone
        password = args.password
    elif os.environ.get("PAKAKUMI_PHONE") and os.environ.get("PAKAKUMI_PASSWORD"):
        phone = os.environ["PAKAKUMI_PHONE"]
        password = os.environ["PAKAKUMI_PASSWORD"]
    else:
        phone = input("Pakakumi phone number: ").strip()
        password = getpass.getpass("Pakakumi password: ")

    state = SessionState()

    P()
    P("=" * 60)
    P("  PAKAKUMI BOT v4 — Quantum Fusion Predictor")
    P("=" * 60)
    if state.data.get("last_session"):
        ls = state.data["last_session"]
        P(f"  Last session: {ls.get('wins',0)}W/{ls.get('losses',0)}L  "
          f"P/L: {ls.get('profit',0):+.2f}")

    P("\n[*] Launching browser...")
    try:
        with BrowserManager(phone, password, headless=args.headless) as browser:
            browser.navigate()
            P("[*] Logging in...")
            if not browser.login():
                P("[FATAL] Login failed. Check phone/password.")
                sys.exit(1)
            P("[*] Login complete.")

            monitor = GameMonitor(browser.page)
            predictor = Predictor()
            cashout_engine = MidRoundCashoutEngine({
                "DYNAMIC_CASHOUT_ENABLED": config.DYNAMIC_CASHOUT_ENABLED,
                "CASHOUT_P1_IMMEDIATE": config.CASHOUT_P1_IMMEDIATE,
                "CASHOUT_P2_EARLY": config.CASHOUT_P2_EARLY,
                "CASHOUT_P4_IMMEDIATE": config.CASHOUT_P4_IMMEDIATE,
                "CASHOUT_TRAILING_STOP": config.CASHOUT_TRAILING_STOP,
                "CASHOUT_MIN_MULTIPLIER": config.MIN_CASHOUT_TARGET,
                "CASHOUT_MAX_WAIT_MS": config.CASHOUT_MAX_WAIT_MS,
                "VELOCITY_WEIGHT": 0.3,
                "CASHIOUT_RATE_WEIGHT": 0.2,
                "TIME_WEIGHT": 0.2,
                "PATTERN_WEIGHT": 0.3,
            })
            verifier = FairnessVerifier()
            browser.set_ws_handler(monitor.handle_ws_message)

            initial_bal = monitor.get_balance_from_dom()
            if initial_bal <= 0:
                initial_bal = config.STARTING_BALANCE

            study_rounds_needed = config.MIN_ROUNDS_FOR_BET
            study_rounds_collected = 0

            # Thread-safe crash queue for background model training
            crash_q = CrashUpdateQueue()

            history = monitor.preload_crash_history()
            for c in history:
                predictor.add_crash(c)
                crash_q.push(c)  # Feed all preloaded into training queue
                study_rounds_collected += 1
            P(f"[*] Preloaded {len(history)} historical crashes")

            # Load full history + component state from DB for persistent learning
            P("[*] Loading historical data for model training...")
            history_loaded = predictor.load_full_history(limit=10000)
            if history_loaded > 0:
                P(f"[*] Loaded {history_loaded} historical rounds into models")
            
            loaded_qstate = predictor.qstate.load_state()
            loaded_dist = predictor.dist_analyzer.load_state()
            loaded_fusion = predictor.fusion.load_state()
            loaded_market = predictor.market.load_state()
            if any([loaded_qstate, loaded_dist, loaded_fusion, loaded_market]):
                P(f"[*] Loaded component states from previous sessions")

            if study_rounds_collected >= study_rounds_needed:
                P(f"[*] Phase 1 complete ({study_rounds_collected} crashes)")

            strategy = Strategy(predictor, initial_bal,
                        training_only=args.training_only,
                        crash_queue=crash_q)

            # Pre-load adaptive_target with all preloaded history so it starts
            # with data immediately — no waiting for queue drain
            for c in history:
                strategy.adaptive_target.add_crash(c)
            if args.training_only:
                P("[*] TRAINING MODE — No real bets will be placed")
            tuner = AutoTuner()
            optimizer = QuantumAnnealingOptimizer()

            # Start background training thread — updates all models without blocking bets
            trainer_thread = threading.Thread(
                target=model_training_loop,
                args=(crash_q, strategy, predictor),
                daemon=True,
            )
            trainer_thread.start()
            P("[*] Background training thread started")

            # Paper trade state
            paper_bal = initial_bal
            paper_wins = 0
            paper_losses = 0
            paper_rounds = 0
            paper_active = None  # (amount, target) of active paper bet
            paper_target_info = None

            last_market_print = 0
            last_verified_round = 0
            last_tune_check = 0
            phase = "market_study"

            def on_tick(mult):
                predictor.set_multiplier(mult)
                deltas = monitor.get_tick_deltas()
                if deltas:
                    predictor.record_tick_delta(deltas[-1])
                    cashout_engine.record_tick(deltas[-1], mult)

                if strategy.active_bet is not None and config.DYNAMIC_CASHOUT_ENABLED:
                    r_id, amount, target, _ = strategy.active_bet
                    patterns = predictor.scan_patterns(round_active=True)

                    # Use MidRoundCashoutEngine for decision
                    cashout_now, confidence, reason = cashout_engine.should_cashout(
                        mult,
                        deltas[-1] if deltas else 999,
                        patterns
                    )

                    if cashout_now:
                        success = monitor.cashout_now()
                        if success:
                            balance_after = monitor.get_balance_from_dom()
                            strategy.record_win(r_id, amount, target, mult)
                            P(f"  [EARLY_CASHOUT] {reason} (conf={confidence:.2f}): KES {amount * (mult - 1):.2f} @ {mult:.2f}x")
                            strategy.active_bet = None
                            cashout_engine.end_round()
                            return

            def on_crash(mult):
                nonlocal study_rounds_collected, paper_wins, paper_losses, paper_rounds
                nonlocal paper_active, paper_target_info, paper_bal
                round_tick_deltas = list(predictor.tick_deltas)
                if mult > 0:
                    predictor.add_crash(mult)
                    study_rounds_collected += 1
                predictor.reset_round()

                # --- Resolve real bet ---
                if strategy.active_bet is not None:
                    r_id, amount, target, _ = strategy.active_bet
                    if mult >= target:
                        strategy.record_win(r_id, amount, target, mult)
                        if strategy.session_manager.is_profit_target_stop():
                            rec = strategy.session_manager.finish_session()
                            strategy.reset_for_new_session()
                            P(f"  [SESSION] Target hit! Compounded to KES {strategy.balance:.2f} — starting new session")
                    else:
                        strategy.record_loss(r_id, amount, target, mult)
                    strategy.active_bet = None
                    cashout_engine.end_round()
                    state.record_bet_result(
                        strategy.history[-1].profit if strategy.history else 0
                    )
                    s = strategy.get_stats()
                    tuner.record_round(mult >= target, target, mult,
                                       s["balance"], 100 if mult >= target else 0)
                    P(f"  Bal: KES {s['balance']:.2f} | "
                      f"{s['wins']}W/{s['losses']}L ({s['win_rate']:.1f}%) | "
                      f"P/L: {s['profit']:+.2f} | "
                      f"{'W'*s['consecutive_wins']}{'L'*s['consecutive_losses']}")

                # --- Resolve paper bet ---
                if paper_active is not None:
                    paper_amount, paper_target = paper_active
                    if mult >= paper_target:
                        profit = paper_amount * (paper_target - 1)
                        paper_bal += profit
                        paper_wins += 1
                        result_label = f"+KES {profit:.2f}"
                    else:
                        paper_bal -= paper_amount
                        paper_losses += 1
                        result_label = f"-KES {paper_amount:.2f}"
                    paper_rounds += 1
                    total = paper_wins + paper_losses
                    wr = paper_wins / total * 100 if total > 0 else 0
                    actual_dir = "UP" if mult >= 2.0 else "DOWN" if mult < 1.5 else "FLAT"
                    pred_dir = "UP" if paper_target >= 2.0 else "DOWN" if paper_target < 1.5 else "FLAT"
                    direction_ok = "✅" if actual_dir == pred_dir else "❌"
                    info = paper_target_info or {}
                    P(f"  [PAPER RESULT] {result_label} | {paper_target:.2f}x → {mult:.2f}x | "
                      f"{direction_ok} (dir: predicted={pred_dir}, actual={actual_dir})")
                    P(f"  [PAPER STATS] {paper_wins}W/{paper_losses}L ({wr:.0f}% WR) | "
                      f"Bal: KES {paper_bal:.2f}")
                    paper_active = None
                    paper_target_info = None
                    cashout_engine.end_round()

                # Push to crash queue — NON-BLOCKING
                crash_q.push(mult)

            def on_round_start(round_id):
                pass

            def on_ws_message(msg_type, data):
                pass

            monitor.on_tick(on_tick)
            monitor.on_crash(on_crash)
            monitor.on_round_start(on_round_start)
            monitor.on_ws_message(on_ws_message)

            p_win = predictor.exact_win_probability(1.5)
            kelly = predictor.kelly_fraction(1.5)
            P(f"[*] Balance: KES {initial_bal:.2f}")
            P(f"[*] Theoretical P(win) @ 1.5x = {p_win:.1%}")
            P(f"[*] Kelly fraction @ 1.5x = {kelly:.4f}")
            P("[*] Session mode: compound growth, predictor-driven exits")
            P(f"[*] Logging: {log_file}")
            P(f"[*] Phase 1: Studying market... ({study_rounds_needed}+ crashes)")
            P("[*] Ctrl+C to stop\n")

            total_sessions_completed = 0

            while True:
                if strategy.should_stop():
                    if strategy.is_session_complete():
                        summary = strategy.get_session_summary()
                        record = strategy.session_manager.finish_session()
                        P(f"\n{'─' * 40}")
                        P(f"  SESSION {record['session']} COMPLETE")
                        P(f"{'─' * 40}")
                        P(f"  P/L: KES {record['pnl']:+.2f} ({record['pnl_pct']:+.1%})")
                        P(f"  Result: {record['wins']}W/{record['losses']}L")
                        P(f"  Duration: {record['duration_m']:.1f}m")
                        P(f"  Reason: {record['reason']}")
                        P(f"  Compound: KES {strategy.session_manager.compound_balance:.2f}")
                        if strategy.session_manager.withdrawn_capital > 0:
                            P(f"  Withdrawn: KES {strategy.session_manager.withdrawn_capital:.2f}")
                        P(f"{'─' * 40}\n")

                        strategy.reset_for_new_session()
                        total_sessions_completed += 1
                        continue
                    else:
                        break

                try:
                    bal = monitor.get_balance_from_dom()
                    if bal > 0:
                        strategy.balance = bal
                        strategy.session_manager.update(bal)

                    # ---- Bet tracking with round lifecycle ----
                    if strategy.active_bet is not None:
                        # Safety timeout: force-resolve if no crash detected for 120s
                        r_id, amount, target, _ = strategy.active_bet
                        if time.time() - getattr(monitor, '_bet_placed_at', 0) > 120:
                            P(f"  [TIMEOUT] No crash detected for 120s, resolving bet as loss")
                            strategy.record_loss(r_id, amount, target)
                            strategy.active_bet = None
                            cashout_engine.end_round()
                            continue
                        time.sleep(0.5)
                        continue

                    if phase == "market_study":
                        qs = predictor.qstate.state_dict()

                        crash_dom = monitor.scrape_latest_crash()
                        if crash_dom > 0:
                            now = time.time()
                            last_time = getattr(monitor, '_last_dom_crash_time', 0)
                            if now - last_time > 10:
                                monitor._last_dom_crash_time = now
                                predictor.add_crash(crash_dom)
                                crash_q.push(crash_dom)
                                study_rounds_collected += 1
                                P(f"  [DOM] Crash: {crash_dom:.2f}x "
                                  f"({study_rounds_collected}/{study_rounds_needed})")

                        if study_rounds_collected % 10 == 0 and study_rounds_collected > 0:
                            P(f"  Market study: {study_rounds_collected}/{study_rounds_needed} "
                              f"rounds | QS={qs.get('confidence',0):.0%}")
                        if study_rounds_collected >= study_rounds_needed:
                            phase = "active"
                            analysis = predictor.market.analyze()
                            P(f"[*] Phase 2: Active betting")
                            P(f"  Regime: {analysis['regime']} "
                              f"(conf={analysis['regime_confidence']:.0%})")
                            P(f"  Recommendation: {analysis['recommended_target']}x "
                              f"(best={analysis['best_target']}x)")
                            if analysis.get("chi_squared"):
                                cs = analysis["chi_squared"]
                                P(f"  Chi²: {cs.get('chi_squared','?'):.2f} "
                                  f"p={cs.get('p_value','?'):.3f} "
                                  f"{'!MANIPULATION?' if cs.get('reject') else 'OK'}")
                            P(f"  Quantum state: {qs.get('observed_regime','?')} "
                              f"(coherence={qs.get('coherence',0):.0%})")
                            initial_target = strategy._last_target
                            P(f"  Initial target:  {initial_target}x")
                        time.sleep(1)
                        continue

                    if monitor.is_betting_open():
                        action, amount, target, cashout_target = strategy.evaluate()

                        if time.time() - last_market_print > 30:
                            a = predictor.last_market_analysis
                            if a:
                                P(f"  Market: {a.get('regime','?'):8s} "
                                  f"conf={a.get('regime_confidence',0):.0%} "
                                  f"rec={a.get('recommended_target','?')}x")
                                if a.get("chi_squared"):
                                    cs = a["chi_squared"]
                                    P(f"  Chi²: {cs.get('chi_squared','?'):.2f} "
                                      f"p={cs.get('p_value','?'):.3f} "
                                      f"{'!MANIPULATION?' if cs.get('reject') else 'OK'}")
                                if a.get("streak_analysis"):
                                    sa = a["streak_analysis"]
                                    if sa.get("anomalous"):
                                        P(f"  ! Anomalous streak: {sa.get('max_consecutive_losses')}L "
                                          f"(P={sa.get('prob_of_worst_streak','?'):.4f})")
                                qsa = a.get("qstate", {})
                                P(f"  Target: {strategy._last_target}x "
                                  f"(dd={strategy.current_drawdown:.1%})")
                                P(f"  QS: {qsa.get('observed_regime','?')} "
                                  f"(conf={qsa.get('confidence',0):.0%} "
                                  f"coh={qsa.get('coherence',0):.0%})")
                                fusion = a.get("fusion", {})
                                P(f"  Fusion: {fusion.get('signal','?')} "
                                  f"(conf={fusion.get('confidence',0):.0%} "
                                  f"c/d={fusion.get('constructive',0)}/{fusion.get('destructive',0)})")
                                if verifier.total_verified > 0:
                                    verifier.print_status()
                                last_market_print = time.time()

                        if time.time() - last_tune_check > 30:
                            tune_result = strategy.run_auto_tune()
                            if tune_result.get("adjust"):
                                P(f"  [TUNE] {tune_result.get('reason','')}")
                                last_tune_check = time.time()

                        if action == Action.SKIP:
                            time.sleep(1)
                        elif action == Action.OBSERVE:
                            time.sleep(1)
                        elif action == Action.BET:
                            if args.training_only:
                                P(f"[TRAINING] Would bet KES {amount:.0f} @ {target}x — blocking")
                                time.sleep(1)
                            elif args.paper_trade:
                                # Paper trade: use simulated balance for decisions
                                original_balance = strategy.balance
                                strategy.balance = paper_bal
                                paper_target, paper_prob, paper_info = strategy.adaptive_target.get_target()
                                strategy.balance = original_balance

                                if paper_bal >= config.MIN_BET_AMOUNT:
                                    paper_amount = max(config.MIN_BET_AMOUNT,
                                                       min(amount, paper_bal * 0.1))
                                    paper_active = (paper_amount, target)
                                    paper_target_info = paper_info
                                    monitor.round_id += 1
                                    rec = predictor.get_recommendation()
                                    P(f"[PAPER] R{monitor.round_id}: KES {paper_amount:.0f} @ {target}x "
                                      f"| pred={paper_info.get('final_target', target):.2f}x "
                                      f"EV={paper_info.get('ev', 0):+.3f} | {rec}")
                                else:
                                    P(f"[PAPER] Insufficient balance: KES {paper_bal:.2f}")
                                cashout_engine.start_round(time.time() * 1000, target, cashout_target, paper_amount if paper_active else 0)
                            else:
                                success = monitor.place_bet(amount, target)
                                if success:
                                    rec = predictor.get_recommendation()
                                    monitor.round_id += 1
                                    strategy.active_bet = (monitor.round_id, amount, target, cashout_target)
                                    monitor._bet_placed_at = time.time()
                                    cashout_engine.start_round(time.time() * 1000, target, cashout_target, amount)
                                    P(f"[BET] R{monitor.round_id}: KES {amount:.0f} @ {target}x | {rec}")
                                else:
                                    time.sleep(1)
                    else:
                        time.sleep(0.1)

                except KeyboardInterrupt:
                    P("\n[*] Stopping...")
                    P("[*] Saving component states for next session...")
                    crash_q.stop()
                    predictor.qstate.save_state()
                    predictor.dist_analyzer.save_state()
                    strategy.calibration_monitor.save_state()
                    predictor.fusion.save_state()
                    predictor.market.save_state()
                    P("[*] States saved.")
                    break
                except Exception as e:
                    P(f"[!] {e}")
                    time.sleep(2)

            s = strategy.get_stats()
        sm = strategy.session_manager
        P(f"\n{'=' * 60}")
        P(f"  FINAL SUMMARY — {sm.total_sessions} compound sessions")
        P(f"{'=' * 60}")
        P(f"  Last session:    {s['wins']}W/{s['losses']}L")
        P(f"  Last session P/L: KES {s['session_profit']:+.2f}")
        P(f"  End balance:     KES {s['balance']:.2f}")
        P(f"  Compound base:  KES {sm.compound_balance:.2f}")
        P(f"  Total profit:    KES {sm.total_profit:+.2f}")
        if sm.withdrawn_capital > 0:
            P(f"  Withdrawn:       KES {sm.withdrawn_capital:.2f}")
        if sm.history:
            P(f"\n  Session history:")
            for rec in sm.history:
                status = "✓" if rec['pnl_pct'] > 0 else "✗"
                P(f"    S{rec['session']}: KES {rec['start_balance']:.0f}→{rec['end_balance']:.0f} "
                  f"({rec['pnl_pct']:+.1%}) {rec['wins']}W/{rec['losses']}L "
                  f"{rec['duration_m']:.0f}m [{status}]")
        P(f"  Max drawdown:   {s.get('drawdown',0):.1%}")
        tuner_stats = tuner.get_stats()
        if tuner_stats:
            P(f"  Auto-tune adj:  {tuner_stats.get('adjustments', 0)}")
        P(f"{'=' * 60}")
        state.save_session(s)

    except Exception as e:
        P(f"[FATAL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
