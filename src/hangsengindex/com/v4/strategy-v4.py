# ===================
# all unit tests are passed, and separate historial data and real time data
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
# 数据模型定义 (Pydantic)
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
        'max_volatility': 25.0,
        'min_correlation': 0.6
    }

class TradingSignal(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    timestamp: pd.Timestamp
    action: str
    quantity: int
    price: float
    rationale: str

# =====================
# 数据处理模块
# =====================
class DataProcessor:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.historical_stats = {}
        self.realtime_data = pd.DataFrame()

    def initialize_historical_data(self, historical_data: List[MarketData]):
        """正确处理历史数据频率"""
        historical_df = self._process_raw_data(historical_data)
        # 正确计算历史平均值
        self.historical_stats['turnover_HSI_avg'] = historical_df['turnover_HSI'].mean()
        self.historical_stats['volatility_avg'] = historical_df['current_VHSI'].mean()

    def add_realtime_data(self, realtime_data: List[MarketData]) -> pd.DataFrame:
        new_data = self._process_raw_data(realtime_data)
        self.realtime_data = pd.concat([self.realtime_data, new_data]).last(f"{self.config.time_window}S")
        return self._generate_features()

    def _process_raw_data(self, raw_data: List[MarketData]) -> pd.DataFrame:
        df = pd.DataFrame([d.dict() for d in raw_data])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        processed = []
        for symbol, group in df.groupby('symbol'):
            # 根据实际数据频率处理
            freq = '2S' if symbol in ['HSI', 'HSCAT100'] else '15S'
            # 确保原始数据已按正确频率生成，此处仅做对齐
            symbol_df = group.set_index('timestamp').resample(freq).last().ffill()
            symbol_df['symbol'] = symbol
            processed.append(symbol_df)
        merged = pd.concat(processed).pivot(columns='symbol', values=['current', 'turnover'])
        merged.columns = ['_'.join(col) for col in merged.columns.values]
        return merged

    def _generate_features(self) -> pd.DataFrame:
        if self.realtime_data.empty:
            return pd.DataFrame()
        cleaned = self.realtime_data.ffill().dropna()
        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']
        # 使用正确的历史平均值计算
        cleaned['volume_ratio'] = cleaned['turnover_HSI'] / self.historical_stats.get('turnover_HSI_avg', 1e6)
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
        analysis['volatility'] = data['current_VHSI'].iloc[-1]
        analysis['correlation'] = data['current_HSI'].rolling(30).corr(data['current_HSCAT100']).iloc[-1]
        analysis['futures_trend'] = data['HSFI_premium'].diff(30).iloc[-1]
        analysis['volume_ratio'] = data['volume_ratio'].iloc[-1]
        return analysis

    def predict_price(self, data: pd.DataFrame) -> float:
        features = data[['HSFI_premium', 'current_VHSI', 'volume_ratio']]
        X = self.scaler.fit_transform(features.dropna())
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

    def generate_signal(self, analysis: dict, pred_price: float) -> TradingSignal:
        timestamp = pd.Timestamp.now()
        # 风险控制
        if analysis['volatility'] > self.config.risk_params['max_volatility']:
            return TradingSignal(
                timestamp=timestamp,
                action="SELL",
                quantity=self.position,
                price=pred_price,
                rationale=f"波动率过高（{analysis['volatility']:.1f}）"
            )
        if analysis['correlation'] < self.config.risk_params['min_correlation']:
            return TradingSignal(
                timestamp=timestamp,
                action="SELL",
                quantity=int(self.position * 0.5),
                price=pred_price,
                rationale=f"跨市场相关性破裂（{analysis['correlation']:.2f}）"
            )
        # 趋势跟踪
        if analysis['futures_trend'] > 0.001 and analysis['volume_ratio'] > 1.2:
            return TradingSignal(
                timestamp=timestamp,
                action="HOLD",
                quantity=0,
                price=pred_price,
                rationale="上涨趋势确认"
            )
        # 默认策略
        sell_qty = max(1, int(self.position * 0.1))
        self.position -= sell_qty
        return TradingSignal(
            timestamp=timestamp,
            action="SELL",
            quantity=sell_qty,
            price=pred_price,
            rationale="常规渐进卖出"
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
# 测试用例修正
# =====================
class TestTradingSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = StrategyConfig()
        cls.historical_data = []
        base_time = datetime(2023, 5, 1)
        total_seconds = 3 * 7 * 24 * 60 * 60  # 3周总秒数

        # 按实际数据频率生成历史数据
        for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]:
            freq = 2 if symbol in ["HSI", "HSCAT100"] else 15
            num_points = total_seconds // freq
            for i in range(num_points):
                timestamp = base_time + timedelta(seconds=i * freq)
                turnover = 1e6 * ((i % 10) + 1)  # 保证正确的统计分布
                cls.historical_data.append(MarketData(
                    symbol=symbol,
                    timestamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    current=10000 + (i % 100),
                    turnover=turnover,
                    high=10000 + (i % 100) + 2,
                    low=10000 + (i % 100) - 2
                ))

        # 实时数据生成保持原逻辑
        base_time = datetime(2023, 5, 22, 9, 30)
        cls.realtime_data = [
            MarketData(
                symbol=symbol,
                timestamp=(base_time + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S"),
                current=10500 + i % 50,
                turnover=1e6 * (i % 5 + 1),
                high=10500 + i % 50 + 1,
                low=10500 + i % 50 - 1
            )
            for i in range(600)
            for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]
        ]

    def test_historical_processing(self):
        processor = DataProcessor(self.config)
        processor.initialize_historical_data(self.historical_data)
        # 验证正确计算历史平均值
        self.assertAlmostEqual(processor.historical_stats['turnover_HSI_avg'], 5.5e6, delta=1e5)

    def test_realtime_processing(self):
        engine = TradingEngine(self.config, self.historical_data)
        for i in range(0, len(self.realtime_data), 30):
            chunk = self.realtime_data[i:i + 30]
            signal = engine.process_realtime_data(chunk)
            self.assertIsInstance(signal, TradingSignal)


if __name__ == "__main__":
    unittest.main(argv=[''], exit=False)