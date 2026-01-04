"""
Technical analysis module for trend detection and momentum analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class TechnicalAnalyzer:
    """
    Technical indicator analyzer for trend detection and momentum.
    
    Analyzes price movements using moving averages, trend slopes,
    and consistency metrics.
    """
    
    def __init__(self, trend_threshold: float = 0.3, ma_short: int = 5, ma_long: int = 15):
        """
        Initialize technical analyzer.
        
        Args:
            trend_threshold: Minimum slope for trend classification (points/period)
            ma_short: Short moving average period
            ma_long: Long moving average period
        """
        self.trend_threshold = trend_threshold
        self.ma_short = ma_short
        self.ma_long = ma_long
    
    def analyze(self, prices: pd.Series) -> Dict:
        """
        Analyze price series for technical signals.
        
        Args:
            prices: Price series (HSI current prices)
            
        Returns:
            Dictionary with technical analysis results:
                - ma5, ma15: Moving averages
                - trend_strength: Normalized trend strength (-1.0 to 1.0)
                - trend_type: 'upward', 'downward', or 'fluctuating'
                - trend_consistency: Consistency score (0.0 to 1.0)
                - momentum: Short-term momentum
        """
        if len(prices) < self.ma_long:
            return self._empty_result()
        
        # Calculate moving averages
        ma_short_val = prices.iloc[-self.ma_short:].mean()
        ma_long_val = prices.iloc[-self.ma_long:].mean()
        
        # Trend strength from MA divergence
        if ma_long_val != 0:
            trend_strength = (ma_short_val - ma_long_val) / ma_long_val
        else:
            trend_strength = 0.0
        
        # Linear regression for trend detection
        x = np.arange(len(prices))
        slope = self._calculate_slope(x, prices.values)
        
        # Normalize slope to -1.0 to 1.0 range
        # Using typical HSI price range for normalization
        normalized_slope = np.tanh(slope / 100.0)
        
        # Classify trend
        if slope > self.trend_threshold:
            trend_type = "upward"
        elif slope < -self.trend_threshold:
            trend_type = "downward"
        else:
            trend_type = "fluctuating"
        
        # Trend consistency (compare short and long term trends)
        short_slope = self._calculate_slope(
            np.arange(self.ma_short), 
            prices.iloc[-self.ma_short:].values
        )
        long_slope = self._calculate_slope(
            np.arange(self.ma_long), 
            prices.iloc[-self.ma_long:].values
        )
        
        # Consistency is high when both slopes have same sign
        if short_slope * long_slope > 0:
            trend_consistency = 1.0
        else:
            trend_consistency = 0.5
        
        # Momentum (recent price change)
        if len(prices) >= 5:
            momentum = (prices.iloc[-1] - prices.iloc[-5]) / prices.iloc[-5]
        else:
            momentum = 0.0
        
        return {
            'ma5': ma_short_val,
            'ma15': ma_long_val,
            'trend_strength': float(np.clip(normalized_slope, -1.0, 1.0)),
            'trend_type': trend_type,
            'trend_consistency': trend_consistency,
            'momentum': momentum,
            'slope': slope
        }
    
    def _calculate_slope(self, x: np.ndarray, y: np.ndarray) -> float:
        """Calculate linear regression slope."""
        if len(x) < 2:
            return 0.0
        
        # Simple linear regression
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def _empty_result(self) -> Dict:
        """Return empty result when insufficient data."""
        return {
            'ma5': 0.0,
            'ma15': 0.0,
            'trend_strength': 0.0,
            'trend_type': 'fluctuating',
            'trend_consistency': 0.0,
            'momentum': 0.0,
            'slope': 0.0
        }
