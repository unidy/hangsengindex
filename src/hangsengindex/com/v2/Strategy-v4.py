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
class MarketDataPoint(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    symbol: str  # 指数代码：HSI/HSFI/VHSI/HSCAT100
    timestamp: str  # 时间戳：YYYY-MM-DD HH:MM:SS
    current: float  # 当前价格
    turnover: Optional[float] = None  # 成交量（仅HSI/HSCAT100）
    high: Optional[float] = None  # 最高价
    low: Optional[float] = None  # 最低价


class StrategyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    initial_units: int = 100  # 初始持仓量
    time_window: int = 600  # 分析窗口（秒）
    risk_params: dict = {  # 风险参数
        'max_volatility': 25.0,  # VHSI波动率阈值
        'min_correlation': 0.6  # 跨市场最小相关系数
    }
    trading_fee: float = 0.0002  # 交易费率


class TradingSignal(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    timestamp: pd.Timestamp
    action: str  # BUY/SELL/HOLD
    quantity: int  # 交易数量
    price: float  # 交易价格
    rationale: str  # 决策依据


# =====================
# 数据处理模块
# =====================
class DataProcessor:
    """多源数据整合与对齐"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.data = pd.DataFrame()

    def add_data(self, raw_data: List[MarketDataPoint]):
        """添加并处理原始数据"""
        # 转换为DataFrame
        df = pd.DataFrame([d.dict() for d in raw_data])
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # 按symbol分类处理
        processed = []
        for symbol, group in df.groupby('symbol'):
            symbol_df = group.set_index('timestamp').resample('2S').ffill()
            symbol_df['symbol'] = symbol
            processed.append(symbol_df)

        # 合并数据
        merged = pd.concat(processed).pivot(columns='symbol', values=['current', 'turnover'])
        merged.columns = ['_'.join(col) for col in merged.columns.values]

        # 维护滚动窗口
        self.data = pd.concat([self.data, merged]).last(f"{self.config.time_window}S")
        return self._clean_data()

    def _clean_data(self):
        """数据清洗与填充"""
        # 前向填充缺失值
        cleaned = self.data.ffill().dropna()
        # 计算基础特征
        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']
        return cleaned


# =====================
# 分析预测模块
# =====================
class MarketAnalyzer:
    """多因子市场分析"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.scaler = StandardScaler()
        self.model = LinearRegression()

    def analyze(self, data: pd.DataFrame) -> dict:
        """生成市场分析报告"""
        analysis = {}

        # 波动率分析（VHSI）
        analysis['volatility'] = data['current_VHSI'].iloc[-1]

        # 跨市场相关性（HSI与HSCAT100）
        analysis['correlation'] = data['current_HSI'].rolling(30).corr(
            data['current_HSCAT100']).iloc[-1]

        # 期货溢价趋势
        analysis['futures_trend'] = data['HSFI_premium'].diff(30).iloc[-1]

        # 量价关系（HSI成交量）
        analysis['volume_ratio'] = (
                data['turnover_HSI'].iloc[-1] /
                data['turnover_HSI'].rolling(60).mean().iloc[-1]
        )
        return analysis

    def predict_price(self, data: pd.DataFrame) -> float:
        """价格预测"""
        features = data[['HSFI_premium', 'current_VHSI', 'volume_ratio']]
        X = self.scaler.fit_transform(features.dropna())
        y = data['current_HSI'].values[-len(X):]

        self.model.fit(X, y)
        return self.model.predict(X[-1:])[0]


# =====================
# 交易策略模块
# =====================
class TradingStrategy:
    """多因子交易决策引擎"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.position = config.initial_units

    def generate_signal(self, analysis: dict, pred_price: float) -> TradingSignal:
        """生成交易信号"""
        timestamp = pd.Timestamp.now()

        # 风险控制检查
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

        # 趋势跟踪策略
        if analysis['futures_trend'] > 0.001 and analysis['volume_ratio'] > 1.2:
            return TradingSignal(
                timestamp=timestamp,
                action="HOLD",
                quantity=0,
                price=pred_price,
                rationale="上涨趋势确认"
            )

        # 默认渐进卖出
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
    """交易系统主引擎"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.processor = DataProcessor(config)
        self.analyzer = MarketAnalyzer(config)
        self.strategy = TradingStrategy(config)

    def process_stream(self, data_stream: List[MarketDataPoint]) -> TradingSignal:
        """处理数据流并生成信号"""
        print(f"\n{' 数据处理中 ':~^50}")
        # 处理原始数据
        processed_data = self.processor.add_data(data_stream)
        print(f"有效数据量：{len(processed_data)}条")

        # 市场分析
        print("\n[市场分析]")
        analysis = self.analyzer.analyze(processed_data)
        print(f"波动率：{analysis['volatility']:.1f} | 相关性：{analysis['correlation']:.2f}")
        print(f"期货溢价趋势：{analysis['futures_trend']:.4f} | 成交量比：{analysis['volume_ratio']:.2f}")

        # 价格预测
        pred_price = self.analyzer.predict_price(processed_data)
        print(f"\n预测价格：{pred_price:.2f} (当前价：{processed_data['current_HSI'].iloc[-1]:.2f})")

        # 生成交易信号
        signal = self.strategy.generate_signal(analysis, pred_price)
        print(f"\n=== 交易信号生成 ===\n{signal}")
        return signal


# =====================
# 测试用例
# =====================
class TestTradingSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 初始化配置
        cls.config = StrategyConfig()

        # 生成测试数据
        base_time = "2023-01-01 09:30:"
        # 修改后的测试数据生成部分，确保所有symbol的turnover有值
        cls.sample_data = [
            MarketDataPoint(
                symbol=symbol,
                timestamp=f"{base_time}{i:02d}",
                current=100 + 10 * (i % 10) + (0.5 if symbol == "HSFI" else 0),
                turnover=1e6 * (i % 10 + 1)  # 所有symbol都提供turnover值
            )
            for i in range(60)
            for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]
        ]

    def test_normal_operation(self):
        """测试正常流程"""
        engine = TradingEngine(self.config)
        signal = engine.process_stream(self.sample_data[:200])  # 确保足够的数据量
        self.assertIn(signal.action, ["SELL", "HOLD"])

    def test_high_volatility(self):
        """测试高波动场景"""
        test_data = self.sample_data.copy()
        # 设置VHSI为高风险值
        for d in test_data:
            if d.symbol == "VHSI":
                d.current = 30.0
        engine = TradingEngine(self.config)
        signal = engine.process_stream(test_data[:200])
        self.assertEqual(signal.action, "SELL")
        self.assertEqual(signal.quantity, 100)

    def test_correlation_breakdown(self):
        """测试相关性破裂"""
        test_data = self.sample_data.copy()
        # 破坏相关性
        for d in test_data:
            if d.symbol == "HSCAT100":
                d.current += 50.0
        engine = TradingEngine(self.config)
        signal = engine.process_stream(test_data[:200])
        self.assertEqual(signal.quantity, 50)


if __name__ == "__main__":
    # 示例运行
    print("=== 交易系统启动 ===")

    # 初始化引擎
    engine = TradingEngine(StrategyConfig())

    # 模拟数据流（每次处理10个数据点）
    for i in range(0, len(TestTradingSystem.sample_data), 10):
        chunk = TestTradingSystem.sample_data[i:i + 10]
        try:
            engine.process_stream(chunk)
        except Exception as e:
            print(f"处理异常：{str(e)}")

    # 运行单元测试
    print("\n=== 执行单元测试 ===")
    unittest.main(argv=[''], exit=False)