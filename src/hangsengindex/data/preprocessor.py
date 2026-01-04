"""
Data preprocessor for multi-frequency data alignment and quality checks.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import logging
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import MarketData
from hangsengindex.core.constants import Symbols

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Multi-frequency data preprocessor.
    
    Aligns data from different instruments with varying frequencies,
    performs interpolation for missing data, and validates data quality.
    """
    
    def __init__(self, base_freq: str = '2S', holidays: Optional[List[str]] = None):
        """
        Initialize data preprocessor.
        
        Args:
            base_freq: Base resampling frequency (default: 2 seconds)
            holidays: List of holiday dates to filter out
        """
        self.base_freq = base_freq
        self.holidays = pd.to_datetime(holidays or [])
    
    def process(self, raw_data: List[MarketData]) -> pd.DataFrame:
        """
        Process raw market data into aligned DataFrame.
        
        Args:
            raw_data: List of MarketData objects
            
        Returns:
            Aligned DataFrame with multi-level columns (metric_symbol format)
            
        Raises:
            ValueError: If raw_data is empty or invalid
        """
        if not raw_data:
            raise ValueError("raw_data cannot be empty")
        
        # Convert to DataFrame grouped by symbol
        data_by_symbol = self._group_by_symbol(raw_data)
        
        if not data_by_symbol:
            raise ValueError("No valid data after grouping")
        
        # Determine time range
        start_time, end_time = self._get_time_range(data_by_symbol)
        full_index = pd.date_range(start=start_time, end=end_time, freq=self.base_freq)
        
        # Align each symbol's data
        aligned_data = {}
        for symbol, df in data_by_symbol.items():
            aligned = self._align_symbol_data(df, symbol, full_index)
            aligned_data[symbol] = aligned
        
        # Merge all symbols
        merged_df = self._merge_symbols(aligned_data)
        
        # Remove holiday data
        if len(self.holidays) > 0:
            merged_df = merged_df[~merged_df.index.normalize().isin(self.holidays)]
        
        return merged_df.dropna(how='all')
    
    def _group_by_symbol(self, raw_data: List[MarketData]) -> Dict[str, pd.DataFrame]:
        """Group market data by symbol."""
        grouped = {}
        
        for data in raw_data:
            symbol = data.symbol
            if symbol not in grouped:
                grouped[symbol] = []
            
            grouped[symbol].append({
                'timestamp': pd.to_datetime(data.timestamp),
                'current': data.current,
                'high': data.high,
                'low': data.low,
                'turnover': data.turnover
            })
        
        # Convert to DataFrames
        result = {}
        for symbol, data_list in grouped.items():
            df = pd.DataFrame(data_list)
            df = df.set_index('timestamp').sort_index()
            result[symbol] = df
        
        return result
    
    def _get_time_range(self, data_by_symbol: Dict[str, pd.DataFrame]) -> tuple:
        """Determine overall time range from all symbols."""
        start_time = min(df.index.min() for df in data_by_symbol.values())
        end_time = max(df.index.max() for df in data_by_symbol.values())
        return start_time, end_time
    
    def _align_symbol_data(self, df: pd.DataFrame, symbol: str, 
                           full_index: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Align single symbol data to base frequency.
        
        Args:
            df: Symbol DataFrame
            symbol: Symbol name
            full_index: Target time index
            
        Returns:
            Aligned DataFrame
        """
        # Resample to base frequency
        resampled = df.resample(self.base_freq).last()
        
        # Interpolate missing values
        # Use cubic spline for price data, forward fill for others
        if 'current' in resampled.columns:
            resampled['current'] = resampled['current'].interpolate(
                method='cubic', limit_direction='both'
            )
        
        # Forward fill other columns
        resampled = resampled.ffill()
        
        # Reindex to full time range
        aligned = resampled.reindex(full_index, method='ffill')
        
        return aligned
    
    def _merge_symbols(self, aligned_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Merge aligned data from all symbols into single DataFrame.
        
        Creates hierarchical columns with format: metric_symbol (e.g., current_HSI)
        """
        merged_frames = []
        
        for symbol, df in aligned_data.items():
            # Rename columns to include symbol
            renamed = df.add_suffix(f'_{symbol}')
            merged_frames.append(renamed)
        
        # Concatenate along columns
        merged = pd.concat(merged_frames, axis=1)
        
        return merged
    
    def validate_data_quality(self, df: pd.DataFrame, 
                             price_gap_threshold: float = 0.015) -> List[Dict]:
        """
        Validate data quality and detect anomalies.
        
        Args:
            df: Processed DataFrame
            price_gap_threshold: Threshold for price gap detection (default: 1.5%)
            
        Returns:
            List of detected quality issues
        """
        issues = []
        
        # Check for price gaps in HSI
        if 'current_HSI' in df.columns:
            hsi_prices = df['current_HSI'].dropna()
            if len(hsi_prices) > 1:
                price_changes = hsi_prices.pct_change().abs()
                gaps = price_changes[price_changes > price_gap_threshold]
                
                for timestamp, gap in gaps.items():
                    issues.append({
                        'type': 'price_gap',
                        'symbol': 'HSI',
                        'timestamp': timestamp,
                        'magnitude': gap,
                        'severity': min(1.0, gap / (price_gap_threshold * 2))
                    })
        
        # Check for missing data
        missing_ratio = df.isnull().sum() / len(df)
        for col, ratio in missing_ratio.items():
            if ratio > 0.1:  # More than 10% missing
                issues.append({
                    'type': 'missing_data',
                    'column': col,
                    'missing_ratio': ratio,
                    'severity': min(1.0, ratio)
                })
        
        # Check for duplicate timestamps
        if df.index.has_duplicates:
            dup_count = df.index.duplicated().sum()
            issues.append({
                'type': 'duplicate_timestamps',
                'count': dup_count,
                'severity': 0.5
            })
        
        if issues:
            logger.warning(f"Data quality issues detected: {len(issues)} issues found")
        
        return issues
