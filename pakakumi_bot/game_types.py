"""
Common types and enums used across the Pakakumi bot.
Centralized to avoid duplicate definitions.
"""


class Action:
    """Trading action decisions"""
    SKIP = "SKIP"
    OBSERVE = "OBSERVE"
    BET = "BET"


class PatternSeverity:
    """Severity levels for pattern alerts"""
    INFO = 0
    WARNING = 1
    HIGH = 2
    CRITICAL = 3
