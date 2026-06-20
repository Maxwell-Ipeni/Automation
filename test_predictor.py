#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, "pakakumi_bot")
import sqlite3
from adaptive_target import AdaptiveTarget

DB_PATH = "/home/mg/Projects/Pakakumi/selenium_bot/data/pakakumi.db"

def get_recent_crashes(limit=50):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT crash_value FROM rounds ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [r["crash_value"] for r in reversed(rows)]

def direction(crash):
    return "UP" if crash >= 2.0 else "DOWN" if crash < 1.5 else "FLAT"

def main():
    history = get_recent_crashes(limit=50)
    print(f"Loaded {len(history)} crashes: {history[-10:]}\n")

    if len(history) < 10:
        print("Need 10+ crashes. Run bot study phase first.")
        return

    train, test = history[:-5], history[-5:]

    at = AdaptiveTarget(window=50, quant_lr=0.005, trend_window=30)

    for c in train:
        at.add_crash(c)

    print(f"Trained on {len(train)} | Testing next {len(test)}\n")

    correct = 0
    for i, actual in enumerate(test):
        target, prob, info = at.get_target()

        actual_dir = direction(actual)
        pred_dir = direction(target)

        print(f"Round {i+1}: Actual={actual:.2f}x ({actual_dir})")
        print(f"  Target:   {target:.3f}x  prob={prob:.3f}  → {pred_dir}  {'✅' if pred_dir == actual_dir else '❌'}")
        print(f"  Blend: quant={info['quant_pred']:.3f} conf={info['quant_conf']:.2f}, "
              f"trend={info['trend_target']:.2f}, high_mult={info['prob_high']:.2f}")
        print(f"  EV: {info['ev']:+.3f}  (raw_blend={info['blended_raw']:.2f}x)")
        print(f"  Trend: rsi={info['indicators']['rsi']:.0f}, hot={info['indicators']['hot']}, "
              f"cold={info['indicators']['cold']}")

        if pred_dir == actual_dir: correct += 1

        at.update(actual)
        print()

    n = len(test)
    print(f"Direction accuracy: {correct}/{n} = {correct/n*100:.0f}%")

    print("\n--- Live predictions for next 3 rounds ---")
    for i in range(3):
        target, prob, info = at.get_target()
        print(f"  Round {n+i+1}: {target:.3f}x (prob={prob:.3f}, rsi={info['indicators']['rsi']:.0f}, "
              f"hot={info['indicators']['hot']}, high_mult={info['prob_high']:.2f})")

if __name__ == "__main__":
    main()