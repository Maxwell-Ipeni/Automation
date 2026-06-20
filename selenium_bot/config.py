import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

DB_PATH = str(DATA_DIR / "pakakumi.db")

# --- Site ---
URL = "https://play.pakakumi.com/"
HOUSE_EDGE = 0.01

# --- Banking ---
STARTING_BALANCE = 100.0
MIN_BET = 10
MAX_BET = 3000
MIN_CASHOUT = 1.05

# --- Kelly ---
KELLY_FRACTION = 0.25  # Fraction of full Kelly (0.25 = quarter Kelly)
MAX_BET_FRACTION = 0.10  # Max fraction of bankroll per bet

# --- Selection ---
TARGET_GRID = [
    1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.42,
    1.50, 1.60, 1.75, 1.80, 1.90, 2.00, 2.50, 3.00,
    5.00, 10.00,
]

# Absolute floor for min target (dynamic value will be >= this)
ABSOLUTE_MIN_TARGET = 1.10

# Absolute floor for EV threshold (dynamic value will be >= this)
ABSOLUTE_MIN_EV = 0.005

# --- Thompson Sampler ---
THOMPSON_PRIOR_ALPHA = 1.0
THOMPSON_PRIOR_BETA = 1.0
THOMPSON_WINDOW = 200
THOMPSON_DECAY = 0.95

# --- Session ---
SESSION_PROFIT_TARGET = 0.20  # 20% profit triggers session end
SESSION_STOP_LOSS = 0.15      # 15% drawdown triggers session end
SESSION_MIN_BETS = 5
SESSION_MAX_DURATION_MIN = 120  # max minutes per session
COOLDOWN_AFTER_LOSSES = 2

# --- Selectors (CSS + XPath for text matching) ---
SELECTORS = {
    "skip_tutorial": "//button[contains(.,'Skip')] , //button[contains(.,'Close')] , //button[contains(.,'Dismiss')]",
    "login_link": "//a[contains(text(),'LOGIN')] , //a[contains(text(),'Login')]",
    "phone_input": "//label[text()='Phone number']/following-sibling::div[1]//input , input[class*='sfhaz1']",
    "password_input": "input[type='password']",
    "login_button": "//button[contains(text(),'Login')]",
    "bet_input": "[class*='bet-input'] input, input[type='number'], [class*='BetInput'] input",
    "cashout_input": "(//input[@type='number'])[2]",
    "bet_button": "button#tour_bet_button",
    "bust_table": "table",
    "bust_row": "tr",
    "latest_bust_link": "a[href*='round'], a[href*='bust']",
    "prev_button": "//button[contains(text(),'Prev')] , //button[contains(text(),'Previous')]",
    "round_label": "[class*='round'], [class*='game']",
    "crash_value": "[class*='crash'], [class*='bust']",
}

# --- Retry / Timeout ---
IMPLICIT_WAIT = 5
PAGE_LOAD_TIMEOUT = 30
BET_TIMEOUT = 120
TICK_POLL_INTERVAL = 0.2
