import os
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATE_DB_PATH = os.path.join(BASE_DIR, "data", "pakakumi_state.db")
MAIN_DB_PATH = os.path.join(BASE_DIR, "pakakumi.db")


def get_state_connection(db_path: str = None):
    if db_path is None:
        db_path = STATE_DB_PATH
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn

URL = "https://play.pakakumi.com/"
HOUSE_EDGE = 0.01
MIN_BET_AMOUNT = 10
MAX_BET_AMOUNT = 3000
MIN_CASHOUT_TARGET = 1.10
MAX_CRASH_MULTIPLIER = 3000

STARTING_BALANCE = 100.0

HISTORY_SIZE = 500

MIN_ROUNDS_FOR_BET = 0

MARKET_LOOKBACK_WINDOWS = [5, 10, 20, 50]
MIN_SAMPLES_FOR_MARKET_ANALYSIS = 5
REGIME_LOOKBACK = 100

P1_TICK_LEAK_THRESHOLD_MS = 5
P2_CONSECUTIVE_PROFITS = 3
CRASH_IMMINENT_THRESHOLD_MS = 20
P3_NO_CASHOUT_PENALTY_TARGET = 1.7
P4_DEAD_AIR_THRESHOLD_MS = 50
P5_EARLY_PROFIT_THRESHOLD_MS = 10
P6_TIGHT_CRASH_DELTA_MS = 300
MIN_MULTIPLIER_FOR_SIGNALS = 1.1

BET_PERCENT = 0.05
MAX_BET_PERCENT = 0.15
BET_THRESHOLD = 60
CASHOUT_TARGET = 1.50
COOLDOWN_MULTIPLIER = 1.0
MAX_BET = 3000
MIN_BET = 10
MAX_TARGET_NORMAL = 5.0
MAX_TARGET_BULLISH = 10.0
ADAPTIVE_TARGET_ENABLED = True
REGIME_HIGH_MULTIPLIER_THRESHOLD = 0.60
COHERENCE_HIGH_MULTIPLIER_THRESHOLD = 0.40
MOMENTUM_HIGH_MULTIPLIER_BOOST = 0.20
SKIP_AFTER_HIGH_CRASH = 10.0
COMPOUND_REINVEST_PCT = 1.0
COMPOUND_WITHDRAW_AFTER_SESSIONS = 5

STATE_FILE = os.path.join(BASE_DIR, "session_state.json")

AUTO_TUNE_FILE = os.path.join(BASE_DIR, "auto_tune_history.json")

LOG_DIR = os.path.join(BASE_DIR, "logs")

DYNAMIC_CASHOUT_ENABLED = True
CASHOUT_P1_IMMEDIATE = True
CASHOUT_P2_EARLY = True
CASHOUT_P4_IMMEDIATE = True
CASHOUT_TRAILING_STOP = True
CASHOUT_TRAILING_THRESHOLD = 1.3
CASHOUT_MAX_WAIT_MS = 2000

EVT_THRESHOLD = 10.0
EVT_TAIL_CONFIDENCE_BOOST = 0.15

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
