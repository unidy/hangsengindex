"""
System-wide constants for HSI Trading System.
"""

from datetime import time
from typing import Tuple


class TradingHours:
    """Trading session time constants."""
    MORNING_START = time(9, 30)
    MORNING_END = time(11, 30)
    AFTERNOON_START = time(13, 0)
    AFTERNOON_END = time(16, 0)
    
    SESSIONS: Tuple[Tuple[time, time], ...] = (
        (MORNING_START, MORNING_END),
        (AFTERNOON_START, AFTERNOON_END)
    )
    
    TOTAL_TRADING_HOURS = 6.5  # Total hours per day


class Thresholds:
    """Default threshold values for various system components."""
    
    # Data Processing
    PRICE_GAP_THRESHOLD = 0.015  # 1.5%
    MIN_PRICE_DATA_POINTS = 5
    
    # Trend Detection
    TREND_THRESHOLD = 0.3  # points/second
    TREND_STRONG_THRESHOLD = 0.7
    
    # Volatility
    VOLATILITY_WARNING = 0.10  # 10%
    VOLATILITY_REDLINE = 0.15  # 15%
    VOLATILITY_HIGH = 0.03
    VOLATILITY_SPIKE_RATIO = 1.8
    
    # Risk Management
    LIQUIDITY_THRESHOLD = 0.7
    CONCENTRATION_LIMIT = 0.30  # 30%
    MAX_SINGLE_TRADE = 200
    
    # Strategy
    BASE_SALE_RATIO = 0.2  # 20%
    TIME_DECAY_POWER = 2
    TIME_URGENT_THRESHOLD = 0.9
    
    # Sentiment
    SENTIMENT_DECAY_RATE = 0.95  # per hour
    
    # Signal Synthesis
    ANOMALY_SEVERITY_THRESHOLD = 0.7


class Symbols:
    """Instrument symbol constants."""
    HSI = "HSI"
    HSFI = "HSFI"
    VHSI = "VHSI"
    HSCAT100 = "HSCAT100"
    
    # Frequency mapping (in seconds)
    FREQUENCIES = {
        HSI: 2,
        HSCAT100: 2,
        HSFI: 15,
        VHSI: 15
    }
    
    # Data window sizes (in data points)
    DEFAULT_WINDOWS = {
        HSI: 390,  # 390 minutes at 2-sec frequency
        VHSI: 100  # Recent news items
    }


class Weights:
    """Weight constants for signal synthesis."""
    TECH_WEIGHT = 0.35
    SENTIMENT_WEIGHT = 0.40
    VOLATILITY_WEIGHT = 0.15
    TIME_PRESSURE_WEIGHT = -0.10
    
    # Prediction horizon weights
    PRED_5MIN = 0.5
    PRED_15MIN = 0.3
    PRED_60MIN = 0.2
    
    # Confidence calculation
    CONF_TECH_CONSISTENCY = 0.4
    CONF_VOL_RATIO = 0.3
    CONF_DATA_COMPLETENESS = 0.3


class StrategyTypes:
    """Strategy type identifiers."""
    TREND_FOLLOWING = "trend_following"
    TIME_URGENCY = "time_urgency"
    MEAN_REVERSION = "mean_reversion"
    DEFAULT = "default"


class PriceStrategies:
    """Price execution strategy identifiers."""
    AGGRESSIVE = "aggressive"
    OPTIMISTIC = "optimistic"
    NORMAL = "normal"
    CAUTIOUS = "cautious"
    URGENT = "urgent"


class OrderActions:
    """Order action types."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
