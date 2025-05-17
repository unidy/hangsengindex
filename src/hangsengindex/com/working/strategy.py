# ===================
# HASE Index Trading Strategy v2.2 (修复版)
# ===================

from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict
from typing import List, Optional
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import unittest


# =====================
# 数据模型定义
# =====================
class MarketData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    symbol: str
    timestamp: str
    current: float
    turnover: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None


class StrategyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    initial_units: int = 100
    time_window: int = 600
    risk_params: dict = {
        'max_volatility': 1.5,
        'min_correlation': 0.6
    }
    trend_params: dict = {
        'window_size': 30,
        'threshold': 0.05
    }


class TradingSignal(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    timestamp: pd.Timestamp
    action: str
    quantity: int
    price: float
    rationale: str


# =====================
# 数据处理模块 (关键修复点)
# =====================
class DataProcessor:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.historical_stats = {}
        self.realtime_data = pd.DataFrame()

    def initialize_historical_data(self, historical_data: List[MarketData]):
        historical_df = self._process_raw_data(historical_data)
        # 列名修复：确保访问正确的字段名称
        self.historical_stats = {
            'turnover_HSI_avg': historical_df['turnover_HSI'].mean(),
            'vix_mean': historical_df['current_VHSI'].mean(),
            'vix_std': historical_df['current_VHSI'].std()
        }

    def _process_raw_data(self, raw_data: List[MarketData]) -> pd.DataFrame:
        df = pd.DataFrame([d.dict() for d in raw_data])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        processed = []

        for symbol, group in df.groupby('symbol'):
            if symbol in ['HSI', 'HSCAT100']:
                freq = '2S'
                method = 'ffill'
            else:
                freq = '15S'
                method = 'nearest'

            symbol_df = (
                group.set_index('timestamp')
                .resample(freq)
                .agg({'current': 'last', 'turnover': 'last'})
                .fillna(method=method)
            )
            symbol_df['symbol'] = symbol
            processed.append(symbol_df.reset_index())

        # 合并并处理列名
        merged = pd.concat(processed)
        merged = merged.pivot(index='timestamp', columns='symbol', values=['current', 'turnover'])
        # 修复列名拼接
        merged.columns = [f"{col[0]}_{col[1]}" for col in merged.columns]
        return merged

    def add_realtime_data(self, realtime_data: List[MarketData]) -> pd.DataFrame:
        new_data = self._process_raw_data(realtime_data)
        self.realtime_data = pd.concat([self.realtime_data, new_data]).last(f"{self.config.time_window}S")
        return self._generate_features()

    def _generate_features(self) -> pd.DataFrame:
        if self.realtime_data.empty:
            return pd.DataFrame()

        cleaned = self.realtime_data.ffill().dropna()
        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']
        cleaned['volume_ratio'] = cleaned['turnover_HSI'] / self.historical_stats['turnover_HSI_avg']
        cleaned['VHSI_zscore'] = (cleaned['current_VHSI'] - self.historical_stats['vix_mean']) / self.historical_stats[
            'vix_std']
        return cleaned


# =====================
# 分析预测模块
# =====================
class MarketAnalyzer:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.scaler = StandardScaler()
        self.model = LinearRegression()

    def analyze(self, data: pd.DataFrame) -> dict:
        analysis = {}
        analysis['volatility'] = data.get('VHSI_zscore', 0)
        analysis['trend_type'] = self._detect_trend(data['current_HSI'])
        analysis['correlation'] = data['current_HSI'].rolling(30).corr(data['current_HSCAT100']).iloc[-1]
        analysis['futures_trend'] = data['HSFI_premium'].diff(30).iloc[-1]
        return analysis

    def _detect_trend(self, prices: pd.Series) -> int:
        window = self.config.trend_params['window_size']
        if len(prices) < window:
            return 3

        x = np.arange(window)
        y = prices[-window:].values
        model = LinearRegression().fit(x.reshape(-1, 1), y)
        slope = model.coef_[0]

        if slope > self.config.trend_params['threshold']:
            return 1
        elif slope < -self.config.trend_params['threshold']:
            return 2
        else:
            return 3

    def predict_price(self, data: pd.DataFrame) -> float:
        features = data[['HSFI_premium', 'VHSI_zscore', 'volume_ratio']].dropna()
        if len(features) < 10:
            return data['current_HSI'].iloc[-1]

        X = self.scaler.fit_transform(features)
        y = data['current_HSI'].values[-len(X):]
        self.model.fit(X, y)
        return self.model.predict(X[-1:])[0]


# =====================
# 交易策略模块
# =====================
class TradingStrategy:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.position = config.initial_units
        self.adjust_ratio = {1: 0.02, 2: 0.2, 3: 0.1}

    def generate_signal(self, analysis: dict, pred_price: float) -> TradingSignal:
        timestamp = pd.Timestamp.now()

        # 风险控制
        if analysis['volatility'] > self.config.risk_params['max_volatility']:
            return self._create_signal(timestamp, "SELL", self.position, pred_price,
                                       f"波动率超标(Z={analysis['volatility']:.1f})")

        if analysis['correlation'] < self.config.risk_params['min_correlation']:
            qty = int(self.position * 0.5)
            self.position -= qty
            return self._create_signal(timestamp, "SELL", qty, pred_price,
                                       f"相关性破裂({analysis['correlation']:.2f})")

        # 趋势调整
        ratio = self.adjust_ratio.get(analysis['trend_type'], 0.1)
        qty = max(1, int(self.position * ratio))
        self.position -= qty
        return self._create_signal(timestamp, "SELL", qty, pred_price,
                                   f"趋势类型{analysis['trend_type']}策略")

    def _create_signal(self, ts, action, qty, price, reason):
        return TradingSignal(
            timestamp=ts,
            action=action,
            quantity=qty,
            price=price,
            rationale=f"{reason} | 剩余仓位:{self.position}"
        )


# =====================
# 主执行引擎
# =====================
class TradingEngine:
    def __init__(self, config: StrategyConfig, historical_data: List[MarketData]):
        self.config = config
        self.processor = DataProcessor(config)
        self.processor.initialize_historical_data(historical_data)
        self.analyzer = MarketAnalyzer(config)
        self.strategy = TradingStrategy(config)

    def process_realtime_data(self, realtime_data: List[MarketData]) -> TradingSignal:
        processed_data = self.processor.add_realtime_data(realtime_data)
        analysis = self.analyzer.analyze(processed_data)
        pred_price = self.analyzer.predict_price(processed_data)
        return self.strategy.generate_signal(analysis, pred_price)


# =====================
# 测试用例
# =====================
class TestFixedStrategy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = StrategyConfig()
        cls.historical_data = []
        base_time = datetime(2023, 5, 1)

        # 生成3周历史数据
        for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]:
            freq = 2 if symbol in ["HSI", "HSCAT100"] else 15
            for i in range(3 * 7 * 24 * 60 * 60 // freq):
                ts = base_time + timedelta(seconds=i * freq)
                turnover = 1e6 * ((i % 10) + 1) if symbol in ["HSI", "HSCAT100"] else None
                cls.historical_data.append(MarketData(
                    symbol=symbol,
                    timestamp=ts.strftime("%Y-%m-%d %H:%M:%S"),
                    current=10000 + (i % 100),
                    turnover=turnover,
                    high=10000 + (i % 100) + 2,
                    low=10000 + (i % 100) - 2
                ))

    def test_basic_flow(self):
        engine = TradingEngine(self.config, self.historical_data)
        test_data = [
            MarketData(
                symbol="HSI",
                timestamp="2023-05-22 14:00:00",
                current=10000,
                turnover=1e6,
                high=10000,
                low=10000
            ),
            MarketData(
                symbol="VHSI",
                timestamp="2023-05-22 14:00:00",
                current=20,
                turnover=None,
                high=None,
                low=None
            )
        ]
        signal = engine.process_realtime_data(test_data)
        self.assertIsInstance(signal, TradingSignal)


if __name__ == "__main__":
    unittest.main(argv=[''], exit=False)