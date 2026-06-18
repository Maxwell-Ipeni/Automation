"""
Crash-game statistics simulator.

This models the PROBABILITY DISTRIBUTION that provably-fair crash games
(Pakakumi, Bustabit, Aviator clones, etc.) are explicitly designed to produce:
for any cashout multiplier m, P(round survives to >= m) ~= (1 - house_edge) / m.

That single design property is *why* the house edge is constant no matter
what cashout strategy you pick. It's not a secret -- it's published openly by
these platforms specifically so players can verify fairness.

This script does NOT try to predict real Pakakumi rounds. It demonstrates,
with the same math these games are built on, why "win rate" and
"profitability" are different axes -- and why no fixed or progressive
staking strategy turns a negative-EV game positive.
"""

import math
import random
import statistics

random.seed(42)

HOUSE_EDGE = 0.01  # 1% -- a commonly cited figure for this game genre


def sample_crash_point(house_edge: float = HOUSE_EDGE) -> float:
    """Draw one crash multiplier from the standard crash-game distribution."""
    u = random.random()
    u = min(u, 1 - 1e-12)  # avoid division by zero
    point = (1 - house_edge) / (1 - u)
    point = math.floor(point * 100) / 100
    return max(1.00, point)


def simulate_fixed_cashout(target: float, rounds: int, bet: float = 1.0):
    """Strategy: always bet `bet`, always try to cash out at `target`x."""
    wins = 0
    total_wagered = 0.0
    total_returned = 0.0
    for _ in range(rounds):
        crash = sample_crash_point()
        total_wagered += bet
        if crash >= target:
            wins += 1
            total_returned += bet * target
        # else: lost the bet, returned 0
    win_rate = wins / rounds
    profit = total_returned - total_wagered
    roi = profit / total_wagered
    return win_rate, profit, roi


def simulate_martingale(target: float, rounds: int, base_bet: float,
                         bankroll: float, max_bet_cap: float = None):
    """
    Classic 'double after a loss, reset after a win' strategy, cashing out
    at a fixed multiplier. Tracks whether the bankroll survives.
    """
    bankroll_path = [bankroll]
    bet = base_bet
    wins = 0
    rounds_played = 0
    ruined = False

    for _ in range(rounds):
        if bankroll < bet:
            ruined = True
            break
        if max_bet_cap and bet > max_bet_cap:
            ruined = True  # table/site bet cap stops the doubling
            break

        crash = sample_crash_point()
        bankroll -= bet  # pay the stake
        rounds_played += 1

        if crash >= target:
            wins += 1
            bankroll += bet * target
            bet = base_bet  # reset after a win
        else:
            bet *= 2  # double after a loss

        bankroll_path.append(bankroll)

    win_rate = wins / rounds_played if rounds_played else 0
    return win_rate, bankroll, ruined, rounds_played, bankroll_path


if __name__ == "__main__":
    N = 200_000

    print(f"Simulating {N:,} rounds per strategy, house edge = {HOUSE_EDGE:.1%}\n")
    print(f"{'Cashout target':>15} | {'Win rate':>9} | {'Net profit (per 1.0 unit bets)':>30} | {'ROI':>8}")
    print("-" * 75)

    targets = [1.10, 1.20, 1.30, 1.43, 1.50, 2.00, 3.00, 5.00, 10.00]
    results = []
    for t in targets:
        wr, profit, roi = simulate_fixed_cashout(t, N)
        results.append((t, wr, profit, roi))
        print(f"{t:>14.2f}x | {wr:>8.1%} | {profit:>30,.2f} | {roi:>7.2%}")

    print("\n--- Martingale (doubling after a loss, cashout target 2.00x) ---")
    base_bet = 1.0
    bankroll = 500.0  # 500x base bet bankroll -- generous by most players' standards
    wr, final_bankroll, ruined, played, path = simulate_martingale(
        target=2.00, rounds=N, base_bet=base_bet, bankroll=bankroll
    )
    print(f"Starting bankroll: {bankroll}")
    print(f"Rounds survived before stopping: {played:,} (out of {N:,} attempted)")
    print(f"Win rate while it lasted: {wr:.1%}")
    print(f"Final bankroll: {final_bankroll:.2f}")
    print(f"Wiped out by an unaffordable doubling streak: {ruined}")

    # Save results for the chart
    import json
    with open("/home/claude/fixed_results.json", "w") as f:
        json.dump(results, f)
