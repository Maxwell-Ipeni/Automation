#!/usr/bin/env python3
"""Quick standalone test of BlendedPredictor"""
import sys
sys.path.insert(0, "pakakumi_bot")
import sqlite3
from blended_predictor import BlendedPredictor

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
        print("Not enough data")
        return

    train, test = history[:-5], history[-5:]
    bp = BlendedPredictor(window=50)

    for c in train:
        bp.add_crash(c)
        bp.update(c)

    print(f"Trained on {len(train)} | Testing next {len(test)}\n")

    correct = 0
    for i, actual in enumerate(test):
        target, conf, info = bp.predict()
        target_dir = "UP" if target >= 2.0 else "DOWN" if target < 1.5 else "FLAT"
        actual_dir = direction(actual)

        print(f"Round {i+1}: Actual={actual:.2f}x ({actual_dir})")
        print(f"  Target={target:.3f}x conf={conf:.2f} → {target_dir} {'✅' if target_dir == actual_dir else '❌'}")
        print(f"  Quant={info['quant_target']}x conf={info['quant_conf']} | Trend={info['trend_target']}x conf={info['trend_conf']}")
        print(f"  RSI={info['rsi']} hot={info['hot_streak']} cold={info['cold_streak']} extreme_boost={info['extreme_boost']} p_extreme={info['p_extreme']}")

        if target_dir == actual_dir:
            correct += 1

        bp.update(actual)
        print()

    n = len(test)
    print(f"Blended Direction Accuracy: {correct}/{n} = {correct/n*100:.0f}%")
    print("\n--- Live predictions ---")
    for i in range(3):
        target, conf, info = bp.predict()
        bp.update(test[i] if i < len(test) else 2.0)
        print(f"  Round {n+i+1}: target={target:.3f}x conf={conf:.2f}  "
              f"(q={info['quant_target']} t={info['trend_target']} "
              f"RSI={info['rsi']} hot={info['hot_streak']} extreme_boost={info['extreme_boost']})")

if __name__ == "__main__":
    main()