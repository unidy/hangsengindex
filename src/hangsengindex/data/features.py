"""
Feature engineering module for technical indicators and derived features.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for market data.
    
    Computes technical indicators, volatility metrics, and cross-market features.
    """
    
    def __init__(self, rsi_window: int = 14, macd_params: tuple = (12, 26, 9),
                 ma_short: int = 5, ma_long: int = 15):
        """
        Initialize feature engineer.
        
        Args:
            rsi_window: RSI calculation window
            macd_params: MACD parameters (fast, slow, signal)
            ma_short: Short moving average period
            ma_long: Long moving average period
        """
        self.rsi_window = rsi_window
        self.macd_fast, self.macd_slow, self.macd_signal = macd_params
        self.ma_short = ma_short
        self.ma_long = ma_long
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw data into feature-rich DataFrame.
        
        Args:
            df: Preprocessed DataFrame with aligned data
            
        Returns:
            DataFrame with additional feature columns
        """
        features = df.copy()
        
        if 'current_HSI' not in features.columns:
            logger.warning("HSI price data not found, skipping feature engineering")
            return features
        
        # Technical indicators
        features = self._add_moving_averages(features)
        features = self._add_rsi(features)
        features = self._add_macd(features)
        
        # Price momentum
        features = self._add_momentum(features)
        
        # Volatility features
        features = self._add_volatility(features)
        
        # Cross-market features
        features = self._add_cross_market_features(features)
        
        # Volume features
        features = self._add_volume_features(features)
        
        return features.dropna(how='all')
    
    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add moving average indicators."""
        if 'current_HSI' in df.columns:
            df[f'ma{self.ma_short}_HSI'] = df['current_HSI'].rolling(self.ma_short).mean()
            df[f'ma{self.ma_long}_HSI'] = df['current_HSI'].rolling(self.ma_long).mean()
            
            # MA crossover signal
            df['ma_diff_HSI'] = df[f'ma{self.ma_short}_HSI'] - df[f'ma{self.ma_long}_HSI']
        
        return df
    
    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Relative Strength Index."""
        if 'current_HSI' in df.columns:
            delta = df['current_HSI'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_window).mean()
            
            rs = gain / loss.replace(0, 1e-10)
            df['rsi_HSI'] = 100 - (100 / (1 + rs))
        
        return df
    
    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add MACD indicator."""
        if 'current_HSI' in df.columns:
            ema_fast = df['current_HSI'].ewm(span=self.macd_fast).mean()
            ema_slow = df['current_HSI'].ewm(span=self.macd_slow).mean()
            
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=self.macd_signal).mean()
            
            df['macd_HSI'] = macd_line
            df['macd_signal_HSI'] = signal_line
            df['macd_diff_HSI'] = macd_line - signal_line
        
        return df
    
    def _add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price momentum features."""
        if 'current_HSI' in df.columns:
            # Rate of change
            df['roc_5_HSI'] = df['current_HSI'].pct_change(5)
            df['roc_15_HSI'] = df['current_HSI'].pct_change(15)
        
        return df
    
    def _add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features."""
        if 'high_HSI' in df.columns and 'low_HSI' in df.columns:
            # True range
            df['volatility_HSI'] = (df['high_HSI'] - df['low_HSI']).rolling(30).mean()
        elif 'current_HSI' in df.columns:
            # Returns-based volatility
            returns = df['current_HSI'].pct_change()
            df['volatility_5min_HSI'] = returns.rolling(5).std()
            df['volatility_15min_HSI'] = returns.rolling(15).std()
            df['volatility_ratio_HSI'] = (
                df['volatility_5min_HSI'] / df['volatility_15min_HSI'].replace(0, 1e-10)
            )
        
        return df
    
    def _add_cross_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add cross-market correlation and divergence features."""
        # HSI-HSCAT100 correlation
        if 'current_HSI' in df.columns and 'current_HSCAT100' in df.columns:
            df['hsi_hscat_corr'] = (
                df['current_HSI'].rolling(30).corr(df['current_HSCAT100'])
            )
        
        # Futures premium
        if 'current_HSI' in df.columns and 'current_HSFI' in df.columns:
            df['futures_premium'] = (
                (df['current_HSFI'] - df['current_HSI']) / df['current_HSI']
            )
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features."""
        if 'turnover_HSI' in df.columns:
            # Volume moving average
            df['volume_ma_HSI'] = df['turnover_HSI'].rolling(300).mean()
            
            # Volume ratio
            df['volume_ratio_HSI'] = (
                df['turnover_HSI'] / df['volume_ma_HSI'].replace(0, 1e-10)
            )
        
        return df
    
    def get_feature_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics of generated features.
        
        Args:
            df: DataFrame with features
            
        Returns:
            Dictionary with feature statistics
        """
        feature_cols = [col for col in df.columns if any(
            indicator in col for indicator in ['ma', 'rsi', 'macd', 'roc', 'volatility', 'corr', 'premium', 'volume']
        )]
        
        summary = {
            'total_features': len(feature_cols),
            'feature_names': feature_cols,
            'completeness': {}
        }
        
        for col in feature_cols:
            if col in df.columns:
                non_null_ratio = df[col].notna().sum() / len(df)
                summary['completeness'][col] = non_null_ratio
        
        return summary
