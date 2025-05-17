# ===================
# all unit tests are passed, but didn't separate historial data and real time data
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
    # trading_fee: float = 0.0000  # 交易费率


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

    ##
    # Input:
    # raw_data = [
    #     {"symbol": "AAPL", "timestamp": "2023-01-01 00:00:00", "current": 150, "turnover": 1000},
    #     {"symbol": "AAPL", "timestamp": "2023-01-01 00:00:03", "current": 151, "turnover": 1050},
    #     {"symbol": "MSFT", "timestamp": "2023-01-01 00:00:01", "current": 300, "turnover": 2000},
    #     {"symbol": "MSFT", "timestamp": "2023-01-01 00:00:04", "current": 302, "turnover": 2100}
    # ]
    # Output:
    # timestamp current_AAPL  current_MSFT  turnover_AAPL  turnover_MSFT
    ##
    def add_data(self, raw_data: List[MarketData]):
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
        cleaned = self.data.ffill().dropna()
        # 基础特征计算
        # HSI 5 秒收益率 反映短期价格变动率，用于趋势判断
        cleaned['HSI_ret_5s'] = cleaned['current_HSI'].pct_change(5)
        # HSFI 溢价率
        # 溢价率为正表示期货价格高于现货，反之则为贴水
        # 常用于判断市场情绪和套利机会
        cleaned['HSFI_premium'] = (cleaned['current_HSFI'] - cleaned['current_HSI']) / cleaned['current_HSI']

        # 新增volume_ratio计算（带滚动窗口容错）
        # 成交量比率
        # 用于判断当前成交量是否异常（大于 1 表示放量，小于 1 表示缩量）
        cleaned['volume_ratio'] = (
            cleaned['turnover_HSI'] /
            cleaned['turnover_HSI'].rolling(60, min_periods=1).mean()
        )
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

    # 实现了金融市场的多维度分析，通过计算波动率、相关性、期货溢价趋势和量价关系，生成市场状态的关键指标
    def analyze(self, data: pd.DataFrame) -> dict:
        """生成市场分析报告"""
        analysis = {}

        # 波动率分析（VHSI） 反映市场对未来 恒生指数波动的预期
        analysis['volatility'] = data['current_VHSI'].iloc[-1]

        # 跨市场相关性（HSI与HSCAT100）
        # 反映大盘股与科技股的联动性：
        # 接近 1：强正相关，走势趋同
        # 接近 - 1：强负相关，走势相反
        # 接近 0：无明显相关性
        analysis['correlation'] = data['current_HSI'].rolling(30).corr(
            data['current_HSCAT100']).iloc[-1]

        # 期货溢价趋势
        # 用于判断期货市场情绪变化趋势：
        # 正值：溢价扩大，看多情绪增强
        # 负值：溢价收缩，看多情绪减弱
        analysis['futures_trend'] = data['HSFI_premium'].diff(30).iloc[-1]

        # 量价关系（HSI成交量）
        # 用于判断市场活跃度变化：
        # 大于 1：放量，市场关注度提升
        # 小于 1：缩量，市场关注度下降
        analysis['volume_ratio'] = (
                data['turnover_HSI'].iloc[-1] /
                data['turnover_HSI'].rolling(60).mean().iloc[-1]
        )
        return analysis

    # 三个关键特征：
    # HSFI_premium：恒生指数期货溢价率（期货与现货价差百分比）
    # current_VHSI：恒生指数波动率指数（市场恐慌 / 乐观情绪）
    # volume_ratio：成交量比率（当前成交量与历史平均比值）
    def predict_price(self, data: pd.DataFrame) -> float:
        """价格预测"""
        features = data[['HSFI_premium', 'current_VHSI', 'volume_ratio']]
        # 特征缩放：使用self.scaler（如 StandardScaler）标准化特征
        X = self.scaler.fit_transform(features.dropna())
        y = data['current_HSI'].values[-len(X):]

        # 训练与预测 线性回归模型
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

    def process_stream(self, data_stream: List[MarketData]) -> TradingSignal:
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

        # 生成300秒数据（满足所有滚动窗口）
        base_time = datetime.strptime("2025-05-13 10:30", "%Y-%m-%d %H:%M")
        cls.sample_data = [
            MarketData(
                symbol=symbol,
                timestamp=(base_time + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S"),
                current=10000 + 50 * (i % 60) + (10 if symbol == "HSFI" else 0),
                turnover=1e6 * (i % 10 + 1),  # 确保所有symbol都有成交量
                high=10000 + 50 * (i % 60) + 2,
                low=10000 + 50 * (i % 60) - 2
            )
            for i in range(300)  # 扩展数据量到5分钟
            for symbol in ["HSI", "HSFI", "VHSI", "HSCAT100"]
        ]

    def test_normal_operation(self):
        """测试正常流程"""
        engine = TradingEngine(self.config)

        # 分批次推送数据（模拟实时流）
        for i in range(0, 300, 30):
            chunk = self.sample_data[i:i + 30]
            processed = engine.processor.add_data(chunk)

            # 验证特征完整性
            if not processed.empty:
                self.assertIn('volume_ratio', processed.columns)
                self.assertFalse(processed['volume_ratio'].isnull().all())

        # 生成最终信号
        signal = engine.process_stream(self.sample_data)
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
        # 破坏相关性并设置VHSI在安全范围内
        for d in test_data:
            if d.symbol == "HSCAT100":
                d.current = 20000 - d.current  # 使HSCAT100与HSI反向变动
            elif d.symbol == "VHSI":
                d.current = 20.0  # 确保波动率不超过阈值

        engine = TradingEngine(self.config)
        signal = engine.process_stream(test_data[:300])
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