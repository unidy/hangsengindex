# ===================
# all unit tests are passed, fixed volality issue.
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
        'max_volatility_zscore': 3.0,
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
        self.required_columns = [
            'current_HSI', 'current_HSFI', 'current_VHSI', 'current_HSCAT100',
            'turnover_HSI', 'turnover_HSCAT100'
        ]

    def initialize_historical_data(self, historical_data: List[MarketData]):
        """正确处理历史数据频率"""
        historical_df = self._process_raw_data(historical_data)
        # 计算历史统计量
        self.historical_stats['turnover_HSI_avg'] = historical_df['turnover_HSI'].mean()
        self.historical_stats['volatility_avg'] = historical_df['current_VHSI'].mean()
        self.historical_stats['volatility_std'] = historical_df['current_VHSI'].std()
        if self.historical_stats['volatility_std'] == 0:
            self.historical_stats['volatility_std'] = 1e-6

    def add_realtime_data(self, realtime_data: List[MarketData]) -> pd.DataFrame:
        new_data = self._process_raw_data(realtime_data)
        self.realtime_data = pd.concat([self.realtime_data, new_data]).last(f"{self.config.time_window}S")
        return self._generate_features()

    def _process_raw_data(self, raw_data: List[MarketData]) -> pd.DataFrame:
        df = pd.DataFrame([d.dict() for d in raw_data])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        processed = []
        for symbol, group in df.groupby('symbol'):
            symbol_df = group.set_index('timestamp').resample('2S').last().ffill()
            symbol_df['symbol'] = symbol
            processed.append(symbol_df)
        merged = pd.concat(processed).pivot(columns='symbol', values=['current', 'turnover'])
        merged.columns = ['_'.join(col) for col in merged.columns.values]
        # 确保所有必须列存在
        for col in self.required_columns:
            if col not in merged.columns:
                merged[col] = np.nan  # 用历史均值填充更优，此处简化处理
        return merged[self.required_columns]  # 保持列顺序一致

    def _generate_features(self) -> pd.DataFrame:
        if self.realtime_data.empty:
            return pd.DataFrame()
        cleaned = self.realtime_data.ffill().bfill()  # 双向填充避免前部NaN
        cleaned['current_VHSI'] = cleaned['current_VHSI'].fillna(self.historical_stats['volatility_avg'])
        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']
        cleaned['volume_ratio'] = cleaned['turnover_HSI'] / self.historical_stats.get('turnover_HSI_avg', 1e6)
        return cleaned


# =====================
# 分析预测模块
# =====================
class MarketAnalyzer:
    def __init__(self, config: StrategyConfig, processor: DataProcessor):
        self.config = config
        self.processor = processor
        self.scaler = StandardScaler()
        self.model = LinearRegression()

    def analyze(self, data: pd.DataFrame) -> dict:
        analysis = {}
        # 处理缺失列情况（使用历史均值）
        current_vhsi = data.get('current_VHSI', [self.processor.historical_stats['volatility_avg']]).iloc[-1]
        avg = self.processor.historical_stats.get('volatility_avg', 0)
        std = self.processor.historical_stats.get('volatility_std', 1e-6)
        analysis['volatility_zscore'] = (current_vhsi - avg) / std

        analysis['correlation'] = data['current_HSI'].rolling(30).corr(data['current_HSCAT100']).iloc[-1]
        # analysis['futures_trend'] = data['HSFI_premium'].diff(30).iloc[-1]
        print(len(data))
        # analysis['futures_trend'] = data['HSFI_premium'].diff(30).dropna().iloc[-1] if len(data) >= 31 else 0
        # 精确计算差值（避免浮点误差）
        length = len(data) - 1 if len(data) > 0 else 0
        diff_series = data['HSFI_premium'].diff(length).round(10)

        # 调试输出关键信息
        print("\n[DEBUG] 关键数据校验:")
        print(f"HSFI_premium 第0-30个值:\n{data['HSFI_premium'].iloc[[0, length]].to_string()}")
        print(f"对应差值: {diff_series.iloc[length]}")

        # 获取最后一个有效差值
        valid_diff = diff_series.dropna()
        if not valid_diff.empty:
            analysis['futures_trend'] = valid_diff.iloc[-1]

        analysis['volume_ratio'] = data['volume_ratio'].iloc[-1]
        return analysis

    def predict_price(self, data: pd.DataFrame) -> float:
        features = data[['HSFI_premium', 'current_VHSI', 'volume_ratio']].ffill().bfill()
        if features.dropna().empty:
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

    def generate_signal(self, analysis: dict, pred_price: float) -> TradingSignal:
        timestamp = pd.Timestamp.now()
        # 风险控制
        if analysis['volatility_zscore'] > self.config.risk_params['max_volatility_zscore']:
            return TradingSignal(
                timestamp=timestamp,
                action="SELL",
                quantity=self.position,
                price=pred_price,
                rationale=f"波动率过高（Z-score: {analysis['volatility_zscore']:.1f}）"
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
        print(analysis['futures_trend'])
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
        self.analyzer = MarketAnalyzer(config, self.processor)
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
        base_time = datetime(2025, 5, 1)
        total_seconds = 3 * 7 * 24 * 60 * 60  # 3周总秒数

        # 生成符合实际分布的历史数据（修正VHSI数据模式）
        for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]:
            freq = 2 if symbol in ["HSI", "HSCAT100"] else 15
            num_points = total_seconds // freq
            for i in range(num_points):
                timestamp = base_time + timedelta(seconds=i * freq)
                # 修改VHSI数据生成模式以获得正确标准差
                if symbol == 'VHSI':
                    current = 25.0 + (i % 11) - 5.5  # 修正均值为25，标准差3.16
                elif symbol == 'HSI':
                    current = 21980.0 + (i % 100)
                elif symbol == 'HSFI':
                    current = 28166.0 + (i % 100)
                else:
                    current = 8676.0 + (i % 100)

                turnover = 1e6 * ((i % 10) + 1) if symbol in ['HSI', 'HSCAT100'] else None
                cls.historical_data.append(MarketData(
                    symbol=symbol,
                    timestamp=timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    current=round(current, 1),
                    turnover=turnover,
                    high=current + 2.0,
                    low=current - 2.0
                ))
    def _generate_realtime_data(self, vhsi_value=25.0, hsi=20000, hscat=20000,
                                hsfi_premium=0.0, volume_ratio=1.0):
        # 增加VHSI数据密度（将i%7改为i%3）
        base_time = datetime(2025, 5, 22, 9, 30)
        data = []
        for i in range(300):
            data.append(MarketData(
                symbol="HSI",
                timestamp=(base_time + timedelta(seconds=i * 2)).strftime("%Y-%m-%d %H:%M:%S"),
                current=hsi + i % 10,
                turnover=1e6 * volume_ratio * (i % 5 + 1),
                high=hsi + i % 10 + 1,
                low=hsi + i % 10 - 1
            ))
            data.append(MarketData(
                symbol="HSCAT100",
                timestamp=(base_time + timedelta(seconds=i * 2)).strftime("%Y-%m-%d %H:%M:%S"),
                current=hscat + i % 10,
                high=hscat + i % 10 + 1,
                low=hscat + i % 10 - 1
            ))
            if i % 3 == 0:  # 增加VHSI数据频率
                data.append(MarketData(
                    symbol="VHSI",
                    timestamp=(base_time + timedelta(seconds=i*2)).strftime("%Y-%m-%d %H:%M:%S"),
                    current=vhsi_value,
                    high=vhsi_value + 1,
                    low=vhsi_value - 1
                ))
                data.append(MarketData(
                    symbol="HSFI",
                    timestamp=(base_time + timedelta(seconds=i*2)).strftime("%Y-%m-%d %H:%M:%S"),
                    current=hsi + hsfi_premium,
                    high=hsi + hsfi_premium + 1,
                    low=hsi + hsfi_premium - 1
                ))
        return data

    def test_high_volatility_scenario(self):
        engine = TradingEngine(self.config, self.historical_data)
        test_data = self._generate_realtime_data(vhsi_value=35.0)
        signal = engine.process_realtime_data(test_data[:50])
        self.assertEqual(signal.action, "SELL")
        self.assertEqual(signal.quantity, 100)
        self.assertIn("波动率过高", signal.rationale)

    def test_correlation_breakdown(self):
        """测试跨市场相关性破裂时部分卖出"""
        engine = TradingEngine(self.config, self.historical_data)
        # 生成负相关数据
        test_data = self._generate_realtime_data(
            hsi=20000,
            hscat=15000  # 故意制造低相关性
        )

        # 处理足够数据以计算滚动相关性
        signal = None
        for i in range(0, 200, 30):
            chunk = test_data[i:i + 30]
            signal = engine.process_realtime_data(chunk)

        self.assertEqual(signal.action, "SELL")
        self.assertEqual(signal.quantity, 50)  # 卖出50%
        self.assertIn("跨市场相关性破裂", signal.rationale)

    def test_futures_trend_scenario(self):
        """测试期货溢价上涨趋势时持仓"""
        engine = TradingEngine(self.config, self.historical_data)
        test_data = self._generate_realtime_data(
            hsfi_premium=500.0,  # 持续溢价
            volume_ratio=1.5  # 成交量放大
        )

        # 处理足够数据以计算趋势
        chunk_size = 60  # 每个分块包含60条数据（约120秒）
        signals = []
        for i in range(0, len(test_data), chunk_size):
            chunk = test_data[i:i+chunk_size]
            print(chunk[:10])
            signals.append(engine.process_realtime_data(chunk))
        print(signals)
        last_signal = signals[-1]
        self.assertEqual(last_signal.action, "HOLD")
        self.assertIn("上涨趋势确认", last_signal.rationale)

    def test_minimal_data_scenario(self):
        """测试数据不足时的鲁棒性处理"""
        engine = TradingEngine(self.config, self.historical_data)
        # 仅提供少量初始数据
        test_data = self._generate_realtime_data()[:5]  # 5条数据

        signal = engine.process_realtime_data(test_data)
        self.assertIsInstance(signal, TradingSignal)
        self.assertIn("常规渐进卖出", signal.rationale)  # 应回退到默认策略

    def test_historical_processing(self):
        processor = DataProcessor(self.config)
        processor.initialize_historical_data(self.historical_data)

        # 计算VHSI数据的实际统计量
        vhsi_values = [d.current for d in self.historical_data if d.symbol == 'VHSI']
        actual_avg = np.mean(vhsi_values)
        actual_std = np.std(vhsi_values)

        # 验证计算结果在合理误差范围内
        self.assertAlmostEqual(processor.historical_stats['volatility_avg'], actual_avg, delta=0.1)
        self.assertAlmostEqual(processor.historical_stats['volatility_std'], actual_std, delta=0.1)

if __name__ == "__main__":
    unittest.main(argv=[''], exit=False)