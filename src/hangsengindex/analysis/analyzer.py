"""
Main market analyzer orchestrator that synthesizes all analysis modules.
"""

import pandas as pd
import numpy as np
from datetime import datetime, time
from typing import Dict, List
import logging
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import MarketSignal, NewsItem
from hangsengindex.core.constants import TradingHours, Weights, Thresholds
from hangsengindex.config import AnalyzerConfig
from .technical import TechnicalAnalyzer
from .sentiment import SentimentAnalyzer
from .volatility import VolatilityCalculator
from .anomaly import AnomalyDetector
from .predictor import Predictor

logger = logging.getLogger(__name__)


class MarketAnalyzer:
    """
    Main market analyzer orchestrating all analysis modules.
    
    Synthesizes technical, sentiment, volatility, and anomaly analysis
    into unified market signals.
    """
    
    def __init__(self, config: AnalyzerConfig = None):
        """
        Initialize market analyzer.
        
        Args:
            config: Analyzer configuration (uses defaults if None)
        """
        self.config = config or AnalyzerConfig()
        
        # Initialize sub-modules
        self.technical = TechnicalAnalyzer(
            trend_threshold=self.config.trend_threshold,
            ma_short=self.config.ma_short,
            ma_long=self.config.ma_long
        )
        self.sentiment = SentimentAnalyzer(
            decay_rate=self.config.sentiment_decay_rate
        )
        self.volatility = VolatilityCalculator(
            short_window=self.config.volatility_short_window,
            long_window=self.config.volatility_long_window
        )
        self.anomaly = AnomalyDetector(
            price_gap_threshold=self.config.price_gap_threshold,
            volatility_spike_ratio=self.config.volatility_spike_ratio
        )
        self.predictor = Predictor()
    
    def analyze(self, df: pd.DataFrame, news_items: List[NewsItem] = None) -> MarketSignal:
        """
        Perform complete market analysis.
        
        Args:
            df: Processed DataFrame with market data
            news_items: Optional list of news items for sentiment analysis
            
        Returns:
            MarketSignal with comprehensive analysis
        """
        try:
            # Extract HSI prices
            if 'current_HSI' not in df.columns or len(df) < self.config.min_price_data:
                logger.warning(f"Insufficient data for analysis: {len(df)} points")
                return self._empty_signal()
            
            prices = df['current_HSI'].dropna()
            
            if len(prices) < self.config.min_price_data:
                return self._empty_signal()
            
            # Run all analysis modules
            tech_signals = self.technical.analyze(prices)
            sentiment_signals = self.sentiment.analyze(news_items or [])
            vol_metrics = self.volatility.calculate(prices)
            anomalies = self.anomaly.detect(prices, vol_metrics)
            
            # Calculate time pressure
            time_factors = self._calculate_time_factors()
            
            # Generate predictions
            predictions = self.predictor.predict(
                prices,
                tech_signals,
                sentiment_signals['score'],
                vol_metrics['current']
            )
            
            # Synthesize final signal
            signal = self._synthesize_signal(
                tech_signals,
                sentiment_signals,
                vol_metrics,
                time_factors,
                predictions,
                anomalies,
                prices.iloc[-1]
            )
            
            return signal
            
        except Exception as e:
            logger.error(f"Analysis error: {e}")
            return self._empty_signal()
    
    def _synthesize_signal(self, tech_signals: Dict, sentiment_signals: Dict,
                          vol_metrics: Dict, time_factors: Dict,
                          predictions: Dict, anomalies: List,
                          current_price: float) -> MarketSignal:
        """Synthesize all signals into unified MarketSignal."""
        
        # Base score calculation with configured weights
        base_score = (
            self.config.tech_weight * tech_signals['trend_strength'] +
            self.config.sentiment_weight * sentiment_signals['score'] +
            self.config.volatility_weight * vol_metrics['current'] +
            self.config.time_pressure_weight * time_factors['time_pressure']
        )
        
        # Prediction score
        pred_weights = np.array([Weights.PRED_5MIN, Weights.PRED_15MIN, Weights.PRED_60MIN])
        pred_values = np.array([
            predictions['pred_5min'],
            predictions['pred_15min'],
            predictions['pred_60min']
        ])
        pred_score = np.dot(pred_weights, pred_values - current_price) / current_price
        
        # Combined score
        final_score = 0.6 * base_score + 0.4 * pred_score
        
        # Anomaly override
        if any(a.severity > Thresholds.ANOMALY_SEVERITY_THRESHOLD for a in anomalies):
            logger.warning("Severe anomaly detected, applying conservative posture")
            final_score = -1.0
        
        # Calculate direction and strength
        direction = 1 if final_score > 0 else (-1 if final_score < 0 else 0)
        strength = float(np.clip(abs(final_score), 0.0, 1.0))
        
        # Calculate confidence
        confidence = self._calculate_confidence(tech_signals, vol_metrics, len(prices))
        
        return MarketSignal(
            direction=direction,
            trend_strength=tech_signals['trend_strength'],
            volatility=vol_metrics['current'],
            time_pressure=time_factors['time_pressure'],
            strength=strength,
            confidence=confidence,
            price=current_price,
            anomalies=[a.to_dict() for a in anomalies],
            metadata={
                'base_score': base_score,
                'pred_score': pred_score,
                'tech_signals': tech_signals,
                'sentiment': sentiment_signals,
                'predictions': predictions
            }
        )
    
    def _calculate_time_factors(self) -> Dict:
        """Calculate time-based factors."""
        now = datetime.now()
        trading_duration = 0.0
        
        for start, end in TradingHours.SESSIONS:
            if start <= now.time() < end:
                session_start = datetime.combine(now.date(), start)
                trading_duration = (now - session_start).total_seconds() / 3600
                break
        
        return {
            'in_trading': trading_duration > 0,
            'time_pressure': min(1.0, trading_duration / TradingHours.TOTAL_TRADING_HOURS)
        }
    
    def _calculate_confidence(self, tech_signals: Dict, vol_metrics: Dict,
                             data_points: int) -> float:
        """Calculate signal confidence."""
        tech_consistency = tech_signals.get('trend_consistency', 0.0)
        vol_ratio = max(0.0, 1.0 - vol_metrics.get('ratio', 1.0))
        data_completeness = min(1.0, data_points / self.config.price_window)
        
        confidence = (
            Weights.CONF_TECH_CONSISTENCY * tech_consistency +
            Weights.CONF_VOL_RATIO * vol_ratio +
            Weights.CONF_DATA_COMPLETENESS * data_completeness
        )
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def _empty_signal(self) -> MarketSignal:
        """Generate empty/neutral signal."""
        return MarketSignal(
            direction=0,
            trend_strength=0.0,
            volatility=0.0,
            time_pressure=0.0,
            strength=0.0,
            confidence=0.0,
            price=0.0,
            anomalies=[],
            metadata={}
        )
