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
    trend_params: dict = {
        'up_threshold': 0.5,
        'down_threshold': -0.5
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
        self.expected_symbols = ['HSI', 'HSFI', 'VHSI', 'HSCAT100']

    def initialize_historical_data(self, historical_data: List[MarketData]):
        """正确处理历史数据频率"""
        historical_df = self._process_raw_data(historical_data)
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

        # 确保处理所有4个标的
        for symbol in self.expected_symbols:
            # 分离当前标的的数据
            symbol_df = df[df['symbol'] == symbol].copy()

            # 处理空数据情况
            if symbol_df.empty:
                start_time = df['timestamp'].min()
                end_time = df['timestamp'].max()
                freq = '2S' if symbol in ['HSI', 'HSCAT100'] else '15S'
                date_range = pd.date_range(start=start_time, end=end_time, freq=freq)
                symbol_df = pd.DataFrame({
                    'timestamp': date_range,
                    'symbol': symbol,
                    'current': np.nan,
                    'turnover': np.nan
                })
            # 特殊处理VHSI数据
            if symbol == "VHSI":
                symbol_df = df[df['symbol'] == symbol].copy()
                # 确保波动率在合理范围（0-100）
                symbol_df['current'] = symbol_df['current'].clip(0, 100)
                # 频率对齐
                symbol_df = symbol_df.set_index('timestamp').resample('15S').last()
                # 使用行业合理值填充缺失数据
                symbol_df['current'] = symbol_df['current'].fillna(20.0)  # 假设市场平均波动率20%
                processed.append(symbol_df[['current']].rename(columns={'current': 'current_VHSI'}))

            # 设置时间索引并重采样
            symbol_df = symbol_df.set_index('timestamp')
            freq = '2S' if symbol in ['HSI', 'HSCAT100'] else '15S'
            symbol_df = symbol_df.resample(freq).last()

            # 前向填充并添加标识列
            symbol_df['symbol'] = symbol
            symbol_df = symbol_df.ffill()
            processed.append(symbol_df[['symbol', 'current', 'turnover']])

        # 合并并生成宽表
        merged = pd.concat(processed)
        pivoted = merged.pivot(columns='symbol', values=['current', 'turnover'])
        pivoted.columns = ['_'.join(col) for col in pivoted.columns.values]

        # 确保所有必要列存在
        required_columns = [
            'current_HSI', 'current_HSFI', 'current_VHSI', 'current_HSCAT100',
            'turnover_HSI', 'turnover_HSCAT100'
        ]
        for col in required_columns:
            if col not in pivoted.columns:
                pivoted[col] = np.nan

        return pivoted.ffill()

    def _generate_features(self) -> pd.DataFrame:
        if self.realtime_data.empty:
            return pd.DataFrame()

        cleaned = self.realtime_data.ffill().dropna()

        # 添加容错处理
        required_columns = ['current_HSI', 'current_HSFI']
        for col in required_columns:
            if col not in cleaned.columns:
                cleaned[col] = np.nan

        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']
        cleaned['volume_ratio'] = cleaned['turnover_HSI'] / self.historical_stats.get('turnover_HSI_avg', 1e6)
        return cleaned.fillna(method='ffill')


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
        # 添加列存在性检查
        required_columns = ['current_VHSI', 'current_HSI', 'current_HSCAT100', 'HSFI_premium']
        for col in required_columns:
            if col not in data.columns:
                data[col] = np.nan
        # 增加波动率合理性检查
        if 'current_VHSI' not in data.columns:
            volatility = 20.0  # 默认波动率
        else:
            raw_vol = data['current_VHSI'].ffill().iloc[-1]
            # 强制波动率在合理范围
            volatility = np.clip(raw_vol, 10.0, 50.0)  # 10%-50%为合理区间

        analysis['volatility'] = volatility
        analysis['correlation'] = data['current_HSI'].rolling(30).corr(data['current_HSCAT100']).ffill().iloc[-1]
        analysis['futures_trend'] = data['HSFI_premium'].diff(30).ffill().iloc[-1]
        analysis['volume_ratio'] = data['volume_ratio'].ffill().iloc[-1]

        # HSI趋势分析（关键修复）
        hsi_series = data['current_HSI'].ffill().dropna()
        if len(hsi_series) >= 2:
            timestamps = hsi_series.index
            start_time = timestamps[0]
            x = np.array([(ts - start_time).total_seconds() for ts in timestamps]).reshape(-1, 1)
            y = hsi_series.values
            model = LinearRegression()
            model.fit(x, y)
            analysis['hsi_slope'] = model.coef_[0] if hasattr(model, 'coef_') else 0
        else:
            analysis['hsi_slope'] = 0
        return analysis

    def predict_price(self, data: pd.DataFrame) -> float:
        required_features = ['HSFI_premium', 'current_VHSI', 'volume_ratio']
        for col in required_features:
            if col not in data.columns:
                data[col] = 0

        features = data[required_features].fillna(0)
        X = self.scaler.fit_transform(features)
        y = data['current_HSI'].values[-len(X):]

        if len(y) < len(X):
            X = X[:len(y)]

        if len(X) == 0:
            return data['current_HSI'].iloc[-1] if not data.empty else 0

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

        # 风险控制（优先级最高）
        if analysis['volatility'] > self.config.risk_params['max_volatility']:
            return TradingSignal(
                timestamp=timestamp,
                action="SELL",
                quantity=self.position,
                price=pred_price,
                rationale=f"波动率过高（{analysis['volatility']:.1f}）"
            )

        # 相关性风控
        if analysis.get('correlation', 1) < self.config.risk_params['min_correlation']:
            return TradingSignal(
                timestamp=timestamp,
                action="SELL",
                quantity=int(self.position * 0.5),
                price=pred_price,
                rationale=f"跨市场相关性破裂（{analysis.get('correlation', 0):.2f}）"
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

        # 默认策略（根据趋势调整）
        base_sell_qty = max(1, int(self.position * 0.1))
        slope = analysis.get('hsi_slope', 0)
        trend_threshold = self.config.trend_params

        # 趋势调整逻辑
        if slope > trend_threshold['up_threshold']:
            adjusted_qty = int(base_sell_qty * 0.2)
            rationale = f"强上升趋势（斜率{slope:.2f}/s）"
        elif slope < trend_threshold['down_threshold']:
            adjusted_qty = int(base_sell_qty * 2)
            rationale = f"强下降趋势（斜率{slope:.2f}/s）"
        else:
            adjusted_qty = base_sell_qty
            rationale = f"波动市场（斜率{slope:.2f}/s）"

        # 最终交易量确定
        sell_qty = min(max(1, adjusted_qty), self.position)
        self.position -= sell_qty

        return TradingSignal(
            timestamp=timestamp,
            action="SELL",
            quantity=sell_qty,
            price=pred_price,
            rationale=f"趋势调整策略：{rationale}，卖出{sell_qty}单位"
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
# 增强测试用例
# =====================
class TestTradingSystem(unittest.TestCase):
    @classmethod
    def _generate_historical_data(self):
        """生成历史数据的实例方法"""
        data = []
        base_time = datetime(2023, 5, 1)
        for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]:
            freq = 2 if symbol in ["HSI", "HSCAT100"] else 15
            for i in range(1000):
                # 特别处理VHSI数据
                if symbol == "VHSI":
                    current = 20.0 + (i % 5)  # 波动率在20-25之间合理波动
                else:
                    current = 10000 + i%100
            for i in range(1000):
                timestamp = base_time + timedelta(seconds=i * freq)
                data.append(MarketData(
                    symbol=symbol,
                    timestamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    current=10000 + i % 100,
                    turnover=1e6 if symbol in ["HSI", "HSCAT100"] else None,
                    high=10000 + i % 100 + 2,
                    low=10000 + i % 100 - 2
                ))
        return data

    # 修正方法定义（添加self参数和默认值）
    def _generate_realtime_data(self, trend_type='normal'):
        """生成实时数据的实例方法"""
        data = []
        base_time = datetime(2023, 5, 22, 9, 30)
        for i in range(300):
            for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]:
                # 生成VHSI合理数据
                if symbol == "VHSI":
                    current = 22.0 + (i % 3)  # 实时波动率在22-24之间
                if symbol == "HSFI" and i % 15 != 0:
                    continue
                else:
                    current = 10000 + (i % 10 - 5)

                # 生成趋势数据
                if trend_type == 'up':
                    current = 10000 + i * 2
                elif trend_type == 'down':
                    current = 10000 - i * 2
                else:
                    current = 10000 + (i % 10 - 5)

                data.append(MarketData(
                    symbol=symbol,
                    timestamp=(base_time + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S"),
                    current=current,
                    turnover=1e6 if symbol in ["HSI", "HSCAT100"] else None,
                    high=current + 1,
                    low=current - 1
                ))
        return data

    def setUp(self):
        self.config = StrategyConfig()
        self.historical_data = self._generate_historical_data()  # 正确调用实例方法
        self.realtime_data = self._generate_realtime_data()     # 正确调用实例方法


    def test_rising_trend(self):
        """测试强上升趋势时的卖出量调整"""
        engine = TradingEngine(self.config, self.historical_data)
        base_time = datetime(2023, 5, 22, 9, 30)

        # 生成持续上涨数据（每秒上涨1点）
        rising_data = []
        for i in range(60):
            timestamp = base_time + timedelta(seconds=i * 2)
            current = 10000 + i * 2  # 每秒上涨1点
            rising_data.append(MarketData(
                symbol="HSI",
                timestamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                current=current,
                turnover=1e6,
                high=current + 1,
                low=current - 1
            ))

        # 处理数据并验证
        for data in rising_data:
            signal = engine.process_realtime_data([data])

        # 斜率计算：2秒间隔，60个点（120秒），总上涨120点 => 斜率1.0/s
        self.assertGreater(signal.quantity, 0)
        self.assertLessEqual(signal.quantity, 2)  # 预期为20%的常规卖出量

    def test_falling_trend(self):
        """测试强下降趋势时的卖出量调整"""
        engine = TradingEngine(self.config, self.historical_data)
        base_time = datetime(2023, 5, 22, 9, 30)

        # 生成持续下跌数据（每秒下跌1点）
        falling_data = []
        for i in range(60):
            timestamp = base_time + timedelta(seconds=i * 2)
            current = 10000 - i * 2  # 每秒下跌1点
            falling_data.append(MarketData(
                symbol="HSI",
                timestamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                current=current,
                turnover=1e6,
                high=current + 1,
                low=current - 1
            ))

        # 处理数据并验证
        for data in falling_data:
            signal = engine.process_realtime_data([data])

        # 斜率计算：每秒下跌1点
        self.assertGreaterEqual(signal.quantity, 20)  # 预期为200%的常规卖出量

    def test_volatility_trigger(self):
        """测试波动率触发全仓卖出"""
        engine = TradingEngine(self.config, self.historical_data)

        # 生成高波动率数据
        volatile_data = []
        for i in range(10):
            volatile_data.append(MarketData(
                symbol="VHSI",
                timestamp=datetime(2023, 5, 22, 9, 30, i).strftime("%Y-%m-%d %H:%M:%S"),
                current=30.0,  # 超过25的阈值
                turnover=None,
                high=30.0,
                low=30.0
            ))

        signal = engine.process_realtime_data(volatile_data)
        self.assertEqual(signal.quantity, 100)
        self.assertIn("波动率过高", signal.rationale)

    def test_normal_trading(self):
        """测试正常交易流程"""
        engine = TradingEngine(self.config, self.historical_data)
        signals = []
        for i in range(0, len(self.realtime_data), 10):
            chunk = self.realtime_data[i:i + 10]
            signal = engine.process_realtime_data(chunk)
            signals.append(signal)
            self.assertIsInstance(signal, TradingSignal)
            self.assertGreaterEqual(signal.quantity, 0)

        # 验证最终仓位
        print(engine.strategy.position)
        self.assertLess(engine.strategy.position, 100)

if __name__ == "__main__":
    unittest.main(argv=[''], exit=False)