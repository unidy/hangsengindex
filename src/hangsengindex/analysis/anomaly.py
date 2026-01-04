"""
Anomaly detection module for market irregularities.
"""

import pandas as pd
import numpy as np
from typing import List, Dict
import logging
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import AnomalyEvent

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Market anomaly detector.
    
    Identifies price gaps, volatility spikes, and other market irregularities.
    """
    
    def __init__(self, price_gap_threshold: float = 0.015, 
                 volatility_spike_ratio: float = 1.8):
        """
        Initialize anomaly detector.
        
        Args:
            price_gap_threshold: Threshold for price gap detection (default: 1.5%)
            volatility_spike_ratio: Ratio threshold for volatility spikes
        """
        self.price_gap_threshold = price_gap_threshold
        self.volatility_spike_ratio = volatility_spike_ratio
    
    def detect(self, prices: pd.Series, volatility_metrics: Dict = None) -> List[AnomalyEvent]:
        """
        Detect anomalies in market data.
        
        Args:
            prices: Price series to analyze
            volatility_metrics: Optional volatility metrics dict
            
        Returns:
            List of detected AnomalyEvent objects
        """
        anomalies = []
        
        if len(prices) < 2:
            return anomalies
        
        # Detect price gaps
        price_gaps = self._detect_price_gaps(prices)
        anomalies.extend(price_gaps)
        
        # Detect volatility spikes
        if volatility_metrics and 'ratio' in volatility_metrics:
            vol_spikes = self._detect_volatility_spikes(volatility_metrics)
            anomalies.extend(vol_spikes)
        
        # Detect volume anomalies (if volume data available)
        # This would require volume data to be passed in
        
        return anomalies
    
    def _detect_price_gaps(self, prices: pd.Series) -> List[AnomalyEvent]:
        """Detect significant price gaps."""
        anomalies = []
        
        # Calculate percentage changes
        price_changes = prices.pct_change().abs()
        
        # Find gaps exceeding threshold
        gaps = price_changes[price_changes > self.price_gap_threshold]
        
        for timestamp, gap_size in gaps.items():
            severity = min(1.0, gap_size / (self.price_gap_threshold * 2))
            
            anomaly = AnomalyEvent(
                anomaly_type='price_gap',
                severity=severity,
                description=f"Price gap of {gap_size:.2%} detected",
                timestamp=timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
                metadata={'gap_size': float(gap_size)}
            )
            anomalies.append(anomaly)
        
        return anomalies
    
    def _detect_volatility_spikes(self, volatility_metrics: Dict) -> List[AnomalyEvent]:
        """Detect volatility spikes."""
        anomalies = []
        
        vol_ratio = volatility_metrics.get('ratio', 1.0)
        
        if vol_ratio > self.volatility_spike_ratio:
            severity = 0.7 + min(0.3, (vol_ratio - self.volatility_spike_ratio) / 0.5)
            
            anomaly = AnomalyEvent(
                anomaly_type='volatility_spike',
                severity=severity,
                description=f"Volatility spike detected (ratio: {vol_ratio:.2f})",
                metadata={'volatility_ratio': vol_ratio}
            )
            anomalies.append(anomaly)
        
        return anomalies
    
    def detect_liquidity_drought(self, volume: pd.Series, 
                                 volume_threshold: float = 0.5) -> List[AnomalyEvent]:
        """
        Detect liquidity droughts.
        
        Args:
            volume: Volume/turnover series
            volume_threshold: Threshold ratio for low volume (default: 50% of average)
            
        Returns:
            List of liquidity anomaly events
        """
        anomalies = []
        
        if len(volume) < 10:
            return anomalies
        
        # Calculate volume moving average
        vol_ma = volume.rolling(30).mean()
        vol_ratio = volume / vol_ma
        
        # Find periods of low liquidity
        low_liquidity = vol_ratio[vol_ratio < volume_threshold]
        
        for timestamp, ratio in low_liquidity.items():
            severity = 1.0 - ratio  # Lower ratio = higher severity
            
            anomaly = AnomalyEvent(
                anomaly_type='liquidity_drought',
                severity=min(1.0, severity),
                description=f"Low liquidity detected (volume at {ratio:.1%} of average)",
                timestamp=timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
                metadata={'volume_ratio': float(ratio)}
            )
            anomalies.append(anomaly)
        
        return anomalies
