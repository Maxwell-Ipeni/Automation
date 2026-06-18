import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

URL = "https://play.pakakumi.com/"
HOUSE_EDGE = 0.01

# -- Betting --
BET_PERCENT = 0.02
MAX_BET_PERCENT = 0.05
MIN_BET = 10
MAX_BET = 3000
CASHOUT_TARGET = 1.42
STARTING_BALANCE = 100.0

# -- Risk scoring --
BET_THRESHOLD = 60
HISTORY_SIZE = 50
MIN_ROUNDS_FOR_BET = 20
SKIP_AFTER_HIGH_CRASH = 20.0

# -- Market analysis --
MARKET_LOOKBACK_WINDOWS = [5, 10, 20, 50]
MIN_SAMPLES_FOR_MARKET_ANALYSIS = 5
REGIME_LOOKBACK = 20

# -- 6 mid-round patterns (crash-point-scanner compatible) --
P1_TICK_LEAK_THRESHOLD_MS = 5
P2_CONSECUTIVE_PROFITS = 3
CRASH_IMMINENT_THRESHOLD_MS = 20
P3_NO_CASHOUT_PENALTY_TARGET = 1.7
P4_DEAD_AIR_THRESHOLD_MS = 50
P5_EARLY_PROFIT_THRESHOLD_MS = 10
P6_TIGHT_CRASH_DELTA_MS = 300
MIN_MULTIPLIER_FOR_SIGNALS = 1.1

# -- Stop loss / cool-down --
SESSION_STOP_LOSS_PCT = 0.20
SESSION_PROFIT_TARGET_PCT = 0.50
DAILY_STOP_LOSS_PCT = 0.35
COOLDOWN_AFTER_LOSSES = 3
COOLDOWN_MULTIPLIER = 2
MAX_CONSECUTIVE_SKIPS = 5
PROFIT_LOCK_THRESHOLD = 0.15
MAX_DAILY_BETS_DEFAULT = 500

# -- State persistence --
STATE_FILE = os.path.join(BASE_DIR, "session_state.json")

# -- Auto tuner --
AUTO_TUNE_EVAL_INTERVAL = 100
AUTO_TUNE_TIER_ADJUST_DELTA = 3
AUTO_TUNE_FILE = os.path.join(BASE_DIR, "auto_tune_history.json")

# -- Logging --
LOG_DIR = os.path.join(BASE_DIR, "logs")

# -- Fusion weights --
FUSION_WEIGHTS = {
    "tick_patterns": 0.20,
    "market_regime": 0.20,
    "streak_analysis": 0.15,
    "quantum_state": 0.20,
    "bayesian": 0.15,
    "distribution": 0.10,
}

# -- Drawdown protection --
DRAWDOWN_HALVE_AT = 0.10
DRAWDOWN_QUARTER_AT = 0.15
DRAWDOWN_STOP_AT = 0.20

# -- Profit lock --
PROFIT_LOCK_RAISE_TARGET_AT = 0.15
PROFIT_LOCK_TIGHTEN_STOP_AT = 0.10

# -- DOM selectors (consolidated, update when Pakakumi changes UI) --
SELECTORS = {
    "login_link": "a:has-text('Login'), a:has-text('Sign in')",
    "phone_input": "input[type='tel'], input[placeholder*='phone'], input[placeholder*='number'], input[type='text']:visible",
    "password_input": "input[type='password']",
    "submit_button": "button:has-text('Login'), button:has-text('Sign in'), button:has-text('Continue')",
    "close_popup": "button:has-text('Skip'), button:has-text('Close'), button:has-text('Dismiss'), button:has-text('OK'), button:has-text('Got it')",
    "bet_input": "input:visible",
    "bet_button": "button:has-text('Bet')",

    "balance_element": "text=/KES/",
    "login_overlay": "#tour_join",
    "deposit_wallet": "a[href='/wallet']",
}
