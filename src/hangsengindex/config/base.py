"""
Base configuration classes for HSI Trading System.
Provides centralized, validated configuration management.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.constants import Thresholds, Weights


@dataclass
class StrategyConfig:
    """
    Strategy engine configuration.
    
    Attributes:
        initial_units: Starting position size
        max_single_order: Maximum order size per trade
        base_sale_ratio: Base percentage of position to sell (0.0-1.0)
        time_decay_power: Exponential decay factor for time urgency
        trend_boost: Amplification factor for trend following (0.0-1.0)
        volatility_dampen: Reduction factor for high volatility (0.0-1.0)
        liquidity_ratio: Minimum position reserve ratio (0.0-1.0)
        trend_strong_threshold: Minimum trend strength for trend strategy
        time_urgent_threshold: Time pressure threshold for urgency strategy
        mean_reversion_vol_range: Volatility range for mean reversion strategy
    """
    initial_units: int = 100
    max_single_order: int = 20
    base_sale_ratio: float = Thresholds.BASE_SALE_RATIO
    time_decay_power: float = Thresholds.TIME_DECAY_POWER
    trend_boost: float = 0.4
    volatility_dampen: float = 0.2
    liquidity_ratio: float = 0.1
    trend_strong_threshold: float = Thresholds.TREND_STRONG_THRESHOLD
    time_urgent_threshold: float = Thresholds.TIME_URGENT_THRESHOLD
    mean_reversion_vol_range: Tuple[float, float] = (0.3, 0.5)
    
    def __post_init__(self):
        """Validate configuration."""
        if self.initial_units <= 0:
            raise ValueError(f"initial_units must be positive: {self.initial_units}")
        if not 0.0 < self.base_sale_ratio <= 1.0:
            raise ValueError(f"base_sale_ratio must be in (0.0, 1.0]: {self.base_sale_ratio}")
        if not 0.0 <= self.liquidity_ratio < 1.0:
            raise ValueError(f"liquidity_ratio must be in [0.0, 1.0): {self.liquidity_ratio}")
        if not 0.0 < self.trend_boost <= 1.0:
            raise ValueError(f"trend_boost must be in (0.0, 1.0]: {self.trend_boost}")
        if not 0.0 <= self.volatility_dampen <= 1.0:
            raise ValueError(f"volatility_dampen must be in [0.0, 1.0]: {self.volatility_dampen}")


@dataclass
class AnalyzerConfig:
    """
    Market analyzer configuration.
    
    Attributes:
        min_price_data: Minimum data points required for analysis
        price_window: Historical price data window size
        news_window: Historical news item buffer size
        tech_weight: Technical indicator weight
        sentiment_weight: Sentiment analysis weight
        volatility_weight: Volatility metric weight
        time_pressure_weight: Time pressure weight (usually negative)
        prediction_windows: Prediction horizons in minutes (5, 15, 60)
        price_gap_threshold: Price jump detection threshold
        volatility_spike_ratio: Volatility spike detection ratio
        trend_threshold: Minimum slope for trend classification
        sentiment_decay_rate: Hourly decay rate for news sentiment
    """
    min_price_data: int = Thresholds.MIN_PRICE_DATA_POINTS
    price_window: int = 390  # 390 data points (minutes)
    news_window: int = 100
    tech_weight: float = Weights.TECH_WEIGHT
    sentiment_weight: float = Weights.SENTIMENT_WEIGHT
    volatility_weight: float = Weights.VOLATILITY_WEIGHT
    time_pressure_weight: float = Weights.TIME_PRESSURE_WEIGHT
    prediction_windows: Tuple[int, int, int] = (5, 15, 60)
    price_gap_threshold: float = Thresholds.PRICE_GAP_THRESHOLD
    volatility_spike_ratio: float = Thresholds.VOLATILITY_SPIKE_RATIO
    trend_threshold: float = Thresholds.TREND_THRESHOLD
    sentiment_decay_rate: float = Thresholds.SENTIMENT_DECAY_RATE
    
    # Technical indicator parameters
    rsi_window: int = 14
    macd_params: Tuple[int, int, int] = (12, 26, 9)
    ma_short: int = 5
    ma_long: int = 15
    volatility_short_window: int = 5  # minutes
    volatility_long_window: int = 15  # minutes
    correlation_window: int = 30
    
    def __post_init__(self):
        """Validate configuration."""
        if self.min_price_data < 2:
            raise ValueError(f"min_price_data must be >= 2: {self.min_price_data}")
        
        # Validate weights sum close to 1.0 (allowing for negative time pressure)
        total_weight = (self.tech_weight + self.sentiment_weight + 
                       self.volatility_weight + abs(self.time_pressure_weight))
        if not 0.8 <= total_weight <= 1.2:
            raise ValueError(f"Weight sum should be close to 1.0, got {total_weight}")


@dataclass
class RiskConfig:
    """
    Risk management configuration.
    
    Attributes:
        volatility_threshold: Warning threshold for volatility
        volatility_redline: Hard limit for volatility
        volatility_dampen: Quantity reduction factor for high volatility
        liquidity_threshold: Minimum acceptable liquidity ratio
        liquidity_dampen: Quantity reduction factor for low liquidity
        concentration_limit: Maximum position concentration ratio
        max_single_trade: Maximum units per single trade
        compliance_enabled: Whether to enforce compliance checks
    """
    volatility_threshold: float = Thresholds.VOLATILITY_WARNING
    volatility_redline: float = Thresholds.VOLATILITY_REDLINE
    volatility_dampen: float = 0.5
    liquidity_threshold: float = Thresholds.LIQUIDITY_THRESHOLD
    liquidity_dampen: float = 0.6
    concentration_limit: float = Thresholds.CONCENTRATION_LIMIT
    max_single_trade: int = Thresholds.MAX_SINGLE_TRADE
    compliance_enabled: bool = True
    
    def __post_init__(self):
        """Validate configuration."""
        if not 0.0 < self.volatility_threshold < self.volatility_redline:
            raise ValueError("volatility_threshold must be less than volatility_redline")
        if not 0.0 < self.liquidity_threshold <= 1.0:
            raise ValueError(f"liquidity_threshold must be in (0.0, 1.0]: {self.liquidity_threshold}")
        if not 0.0 < self.concentration_limit <= 1.0:
            raise ValueError(f"concentration_limit must be in (0.0, 1.0]: {self.concentration_limit}")


@dataclass
class SystemConfig:
    """
    Overall system configuration combining all sub-configurations.
    
    Attributes:
        strategy: Strategy engine configuration
        analyzer: Market analyzer configuration
        risk: Risk management configuration
        base_frequency: Base resampling frequency in seconds
        enable_logging: Whether to enable detailed logging
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    base_frequency: str = '2S'
    enable_logging: bool = True
    log_level: str = 'INFO'
    
    def __post_init__(self):
        """Validate system configuration."""
        valid_log_levels = {'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'}
        if self.log_level not in valid_log_levels:
            raise ValueError(f"log_level must be one of {valid_log_levels}, got {self.log_level}")
    
    @classmethod
    def create_development(cls) -> 'SystemConfig':
        """Create development configuration with relaxed thresholds."""
        return cls(
            strategy=StrategyConfig(initial_units=100),
            analyzer=AnalyzerConfig(
                min_price_data=5,
                price_window=60  # Shorter window for dev
            ),
            risk=RiskConfig(
                volatility_threshold=0.12,
                volatility_redline=0.20
            ),
            log_level='DEBUG'
        )
    
    @classmethod
    def create_production(cls) -> 'SystemConfig':
        """Create production configuration with strict thresholds."""
        return cls(
            strategy=StrategyConfig(
                initial_units=1000,
                base_sale_ratio=0.1  # More conservative
            ),
            analyzer=AnalyzerConfig(
                min_price_data=10,
                price_window=390  # Full day
            ),
            risk=RiskConfig(
                volatility_threshold=0.08,
                volatility_redline=0.15
            ),
            log_level='INFO'
        )
    
    def to_dict(self) -> Dict:
        """Convert configuration to dictionary."""
        return {
            'strategy': self.strategy.__dict__,
            'analyzer': self.analyzer.__dict__,
            'risk': self.risk.__dict__,
            'base_frequency': self.base_frequency,
            'enable_logging': self.enable_logging,
            'log_level': self.log_level
        }
