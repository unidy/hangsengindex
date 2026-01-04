"""
Volatility calculation module for intraday volatility metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class VolatilityCalculator:
    """
    Intraday volatility calculator.
    
    Computes short-term and long-term volatility metrics,
    volatility ratios, and Z-scores for risk assessment.
    """
    
    def __init__(self, short_window: int = 5, long_window: int = 15):
        """
        Initialize volatility calculator.
        
        Args:
            short_window: Short-term window in periods (default: 5 minutes)
            long_window: Long-term window in periods (default: 15 minutes)
        """
        self.short_window = short_window
        self.long_window = long_window
    
    def calculate(self, prices: pd.Series) -> Dict:
        """
        Calculate volatility metrics from price series.
        
        Args:
            prices: Price series (HSI current prices)
            
        Returns:
            Dictionary with volatility metrics:
                - current: Current (short-term) volatility
                - long_term: Long-term volatility
                - ratio: Short-term / long-term ratio
                - z_score: Z-score relative to long-term mean
        """
        if len(prices) < self.long_window:
            return self._empty_result()
        
        # Calculate returns
        returns = prices.pct_change().dropna()
        
        if len(returns) < self.long_window:
            return self._empty_result()
        
        # Short-term volatility (most recent)
        short_returns = returns.iloc[-self.short_window:]
        short_vol = float(np.std(short_returns))
        
        # Long-term volatility
        long_returns = returns.iloc[-self.long_window:]
        long_vol = float(np.std(long_returns))
        
        # Volatility ratio
        if long_vol > 0:
            vol_ratio = short_vol / long_vol
        else:
            vol_ratio = 1.0
        
        # Z-score (how many standard deviations from mean)
        if len(returns) > self.long_window:
            hist_mean = returns.mean()
            hist_std = returns.std()
            if hist_std > 0:
                z_score = (short_vol - hist_mean) / hist_std
            else:
                z_score = 0.0
        else:
            z_score = 0.0
        
        return {
            'current': short_vol,
            'long_term': long_vol,
            'ratio': vol_ratio,
            'z_score': float(z_score)
        }
    
    def calculate_with_vhsi(self, prices: pd.Series, vhsi_values: pd.Series,
                            historical_vhsi_mean: float, historical_vhsi_std: float) -> Dict:
        """
        Calculate volatility with VHSI integration.
        
        Args:
            prices: HSI price series
            vhsi_values: VHSI (volatility index) series
            historical_vhsi_mean: Historical VHSI mean for normalization
            historical_vhsi_std: Historical VHSI standard deviation
            
        Returns:
            Enhanced volatility metrics including VHSI Z-score
        """
        base_metrics = self.calculate(prices)
        
        if len(vhsi_values) > 0 and historical_vhsi_std > 0:
            current_vhsi = vhsi_values.iloc[-1]
            vhsi_z_score = (current_vhsi - historical_vhsi_mean) / historical_vhsi_std
            base_metrics['vhsi_z_score'] = float(vhsi_z_score)
            base_metrics['vhsi_current'] = float(current_vhsi)
        else:
            base_metrics['vhsi_z_score'] = 0.0
            base_metrics['vhsi_current'] = 0.0
        
        return base_metrics
    
    def _empty_result(self) -> Dict:
        """Return empty result when insufficient data."""
        return {
            'current': 0.0,
            'long_term': 0.0,
            'ratio': 1.0,
            'z_score': 0.0
        }
