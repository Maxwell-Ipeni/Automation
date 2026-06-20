"""
DEPRECATED: This module is kept for backward compatibility only.
All prediction logic has been consolidated into predictor.py.
Please update your imports to use predictor.Predictor and types.Action/PatternSeverity.
"""
import warnings

warnings.warn(
    "enhanced_predictor is deprecated. Use predictor.Predictor and game_types.Action/PatternSeverity instead.",
    DeprecationWarning,
    stacklevel=2,
)

from predictor import Predictor


EnhancedPredictor = Predictor

CrashPatternDatabase = type("CrashPatternDatabase", (), {"CRITICAL": 3})