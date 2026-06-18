import time
import sys
import os
import argparse
import logging
import getpass
from logging.handlers import RotatingFileHandler

from browser import BrowserManager
from monitor import GameMonitor
from predictor import Predictor, Action
from strategy import Strategy
from state_manager import SessionState
from fairness_verifier import FairnessVerifier
from simulated_annealing import QuantumAnnealingOptimizer
from auto_tuner import AutoTuner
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
    args = parser.parse_args()

    log_file = setup_logging()
    logger = logging.getLogger("main")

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
            browser.login()
            P("[*] Login complete.")

            monitor = GameMonitor(browser.page)
            predictor = Predictor()
            verifier = FairnessVerifier()
            browser.set_ws_handler(monitor.handle_ws_message)

            initial_bal = monitor.get_balance_from_dom()
            if initial_bal <= 0:
                initial_bal = config.STARTING_BALANCE

            study_rounds_needed = config.MIN_ROUNDS_FOR_BET
            study_rounds_collected = 0

            history = monitor.preload_crash_history()
            for c in history:
                predictor.add_crash(c)
                study_rounds_collected += 1
            P(f"[*] Preloaded {len(history)} historical crashes")
            if study_rounds_collected >= study_rounds_needed:
                P(f"[*] Phase 1 complete ({study_rounds_collected} crashes)")

            strategy = Strategy(predictor, initial_bal)
            tuner = AutoTuner()
            optimizer = QuantumAnnealingOptimizer()

            last_market_print = 0
            last_verified_round = 0
            last_tune_check = 0
            phase = "market_study"

            def on_tick(mult):
                predictor.set_multiplier(mult)
                deltas = monitor.get_tick_deltas()
                if deltas:
                    predictor.record_tick_delta(deltas[-1])

            def on_crash(mult):
                nonlocal study_rounds_collected
                nonlocal last_verified_round
                if mult > 0:
                    predictor.add_crash(mult)
                    study_rounds_collected += 1
                predictor.reset_round()
                if strategy.active_bet is not None:
                    r_id, amount, target = strategy.active_bet
                    if mult >= target:
                        strategy.record_win(r_id, amount, target, mult)
                    else:
                        strategy.record_loss(r_id, amount, target)
                    strategy.active_bet = None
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

            def on_round_start(round_id):
                pass

            def on_ws_message(msg_type, data):
                pass

            monitor.on_tick(on_tick)
            monitor.on_crash(on_crash)
            monitor.on_round_start(on_round_start)
            monitor.on_ws_message(on_ws_message)

            p_win = predictor.exact_win_probability()
            kelly = predictor.kelly_fraction()
            P(f"[*] Balance: KES {initial_bal:.2f}")
            P(f"[*] Theoretical P(win) @ {config.CASHOUT_TARGET}x = {p_win:.1%}")
            P(f"[*] Kelly fraction @ {config.CASHOUT_TARGET}x = {kelly:.4f}")
            P(f"[*] Logging: {log_file}")
            P(f"[*] Phase 1: Studying market... ({study_rounds_needed}+ crashes)")
            P("[*] Ctrl+C to stop\n")

            while not strategy.should_stop():
                try:
                    bal = monitor.get_balance_from_dom()
                    if bal > 0:
                        strategy.balance = bal
                    if not state.check_daily_limits():
                        P("[STOP] Daily limit reached")
                        break

                    if strategy.active_bet is not None:
                        r_id, amount, target = strategy.active_bet
                        snap = getattr(monitor, '_round_balance_snapshot', 0)
                        if snap == 0:
                            monitor._round_balance_snapshot = \
                                monitor.get_balance_from_dom()
                            monitor._round_start = time.time()

                        if monitor.is_betting_open():
                            bal = monitor.get_balance_from_dom()
                            if bal >= snap + amount * 0.5:
                                profit = bal - snap
                                strategy.record_win(r_id, amount, target,
                                                    1 + profit / amount)
                                P(f"  [✓] Won: KES {profit:+.2f}")
                            else:
                                strategy.record_loss(r_id, amount, target)
                                P(f"  [✗] Lost: {target}x")
                            strategy.active_bet = None
                        elif time.time() - monitor._round_start > 120:
                            strategy.record_loss(r_id, amount, target)
                            strategy.active_bet = None
                            P(f"  [✗] Timeout: {target}x")

                        if strategy.active_bet is not None:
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
                            tier_name = strategy.tier_manager.get_current_tier_name()
                            tier_target = strategy.tier_manager.get_current_target()
                            P(f"  Initial tier:  {tier_name} @ {tier_target}x")
                        time.sleep(1)
                        continue

                    if monitor.is_betting_open():
                        action, amount, target = strategy.evaluate()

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
                                tier_name = strategy.tier_manager.get_current_tier_name()
                                tier_target = strategy.tier_manager.get_current_target()
                                P(f"  Tier: {tier_name:10s} @ {tier_target}x "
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
                                recs = tune_result.get("recommendations", {})
                                if recs.get("score_delta"):
                                    P(f"  Tier threshold adj: {recs['score_delta']:+d}")
                            last_tune_check = time.time()

                        if action == Action.SKIP:
                            time.sleep(1)
                        elif action == Action.OBSERVE:
                            time.sleep(1)
                        elif action == Action.BET:
                            success = monitor.place_bet(amount, target)
                            if success:
                                rec = predictor.get_recommendation()
                                tier_name = strategy.tier_manager.get_current_tier_name()
                                monitor.round_id += 1
                                strategy.active_bet = (monitor.round_id, amount, target)
                                P(f"[BET] R{monitor.round_id}: KES {amount:.0f} @ {target}x "
                                  f"[{tier_name}] | {rec}")
                            else:
                                time.sleep(1)
                    else:
                        time.sleep(0.1)

                except KeyboardInterrupt:
                    P("\n[*] Stopping...")
                    break
                except Exception as e:
                    P(f"[!] {e}")
                    time.sleep(2)

            s = strategy.get_stats()
        P(f"\n{'=' * 60}")
        P(f"  SESSION SUMMARY")
        P(f"{'=' * 60}")
        P(f"  Rounds played:  {s['wins'] + s['losses']}")
        P(f"  Rounds skipped: {s['skipped']}")
        P(f"  Wins: {s['wins']}  Losses: {s['losses']}")
        P(f"  Win rate:       {s['win_rate']:.1f}%")
        P(f"  End balance:    KES {s['balance']:.2f}")
        P(f"  Net profit:     KES {s['profit']:+.2f}")
        P(f"  Session P/L:    KES {s['session_profit']:+.2f}")
        P(f"  Final tier:     {s.get('tier','?')} @ {s.get('target',0)}x")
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
