"""
Prediction module for multi-horizon price forecasting.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class Predictor:
    """
    Multi-horizon price predictor.
    
    Generates short-term (5-min), medium-term (15-min), and long-term (60-min)
    price predictions using technical indicators and sentiment.
    """
    
    def __init__(self):
        """Initialize predictor."""
        pass
    
    def predict(self, prices: pd.Series, technical_signals: Dict,
                sentiment_score: float, volatility: float) -> Dict:
        """
        Generate multi-horizon predictions.
        
        Args:
            prices: Historical price series
            technical_signals: Technical analysis results
            sentiment_score: Sentiment analysis score (-1.0 to 1.0)
            volatility: Current volatility metric
            
        Returns:
            Dictionary with predictions:
                - pred_5min: 5-minute ahead prediction
                - pred_15min: 15-minute ahead prediction
                - pred_60min: 60-minute ahead prediction
        """
        if len(prices) < 5:
            return self._simple_prediction(prices)
        
        current_price = prices.iloc[-1]
        trend_strength = technical_signals.get('trend_strength', 0.0)
        
        # 5-minute prediction (technical + sentiment)
        pred_5min = current_price * (1 + 0.003 * trend_strength + 0.002 * sentiment_score)
        
        # 15-minute prediction (add volatility adjustment)
        pred_15min = pred_5min * (1 + 0.0015 * trend_strength - 0.0003 * volatility)
        
        # 60-minute prediction (mean reversion component)
        if len(prices) >= 60:
            hourly_base = prices.iloc[-60:].mean()
        else:
            hourly_base = current_price
        
        pred_60min = hourly_base * (1 + 0.001 * sentiment_score)
        
        return {
            'pred_5min': max(0.0, pred_5min),
            'pred_15min': max(0.0, pred_15min),
            'pred_60min': max(0.0, pred_60min)
        }
    
    def _simple_prediction(self, prices: pd.Series) -> Dict:
        """Simple prediction when insufficient data."""
        last_price = prices.iloc[-1] if len(prices) > 0 else 0.0
        return {
            'pred_5min': last_price,
            'pred_15min': last_price,
            'pred_60min': last_price
        }
"""
Prediction module for multi-horizon price forecasting.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class Predictor:
    """
    Multi-horizon price predictor.
    
    Generates short-term (5-min), medium-term (15-min), and long-term (60-min)
    price predictions using technical indicators and sentiment.
    """
    
    def __init__(self):
        """Initialize predictor."""
        pass
    
    def predict(self, prices: pd.Series, technical_signals: Dict,
                sentiment_score: float, volatility: float) -> Dict:
        """
        Generate multi-horizon predictions.
        
        Args:
            prices: Historical price series
            technical_signals: Technical analysis results
            sentiment_score: Sentiment analysis score (-1.0 to 1.0)
            volatility: Current volatility metric
            
        Returns:
            Dictionary with predictions:
                - pred_5min: 5-minute ahead prediction
                - pred_15min: 15-minute ahead prediction
                - pred_60min: 60-minute ahead prediction
        """
        if len(prices) < 5:
            return self._simple_prediction(prices)
        
        current_price = prices.iloc[-1]
        trend_strength = technical_signals.get('trend_strength', 0.0)
        
        # 5-minute prediction (technical + sentiment)
        pred_5min = current_price * (1 + 0.003 * trend_strength + 0.002 * sentiment_score)
        
        # 15-minute prediction (add volatility adjustment)
        pred_15min = pred_5min * (1 + 0.0015 * trend_strength - 0.0003 * volatility)
        
        # 60-minute prediction (mean reversion component)
        if len(prices) >= 60:
            hourly_base = prices.iloc[-60:].mean()
        else:
            hourly_base = current_price
        
        pred_60min = hourly_base * (1 + 0.001 * sentiment_score)
        
        return {
            'pred_5min': max(0.0, pred_5min),
            'pred_15min': max(0.0, pred_15min),
            'pred_60min': max(0.0, pred_60min)
        }
    
    def _simple_prediction(self, prices: pd.Series) -> Dict:
        """Simple prediction when insufficient data."""
        last_price = prices.iloc[-1] if len(prices) > 0 else 0.0
        return {
            'pred_5min': last_price,
            'pred_15min': last_price,
            'pred_60min': last_price
        }
