import pandas as pd
import numpy as np
from pydantic import BaseModel
from typing import List, Dict
from sklearn.preprocessing import MinMaxScaler
from fbprophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import unittest


# =====================
# 数据模型定义 (Pydantic)
# =====================
class RawDataModel(BaseModel):
    date: str
    time: str
    status: str
    current: float
    turnover: float
    high: float
    low: float
    change: float
    percent: float


class StrategyConfig(BaseModel):
    initial_units: int = 100
    lstm_lookback: int = 60
    max_time: int = 600
    phase_interval: int = 30
    impact_factor: float = 0.01
    stop_loss: float = 0.95


class TradingOrder(BaseModel):
    timestamp: pd.Timestamp
    action: str  # BUY/SELL/HOLD
    quantity: int
    expected_price: float
    predicted_impact: float


# =====================
# 核心策略模块
# =====================
class HASEStrategy:
    """高频交易策略引擎"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.scaler = MinMaxScaler()
        self._init_models()

    def _init_models(self):
        """初始化预测模型"""
        # LSTM价格预测器
        self.lstm_model = Sequential([
            LSTM(32, input_shape=(self.config.lstm_lookback, 1)),
            Dense(10)  # 预测未来10个时间点
        ])
        self.lstm_model.compile(optimizer='adam', loss='mse')

        # Prophet趋势修正器
        self.prophet_model = Prophet(
            daily_seasonality=True,
            yearly_seasonality=False,
            weekly_seasonality=False
        )

    def preprocess_data(self, raw_data: List[RawDataModel]) -> pd.DataFrame:
        """数据预处理管道"""
        df = pd.DataFrame([d.dict() for d in raw_data])

        # 时间戳处理
        df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'])
        df = df.set_index('timestamp').sort_index()

        # 处理不同频率数据
        return df.resample('2S').ffill().dropna()

    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """特征工程管道"""
        # 基础特征
        df['returns'] = df['current'].pct_change()
        df['volatility'] = df['returns'].rolling(30).std()

        # 市场情绪指标
        df['pressure'] = (df['high'] - df['current']) / (df['high'] - df['low']).replace(0, 1e-5)

        # 量价背离指标
        df['volume_change'] = df['turnover'].pct_change()
        df['price_volume_div'] = df['returns'] - df['volume_change']
        return df.dropna()

    def predict_prices(self, df: pd.DataFrame) -> np.ndarray:
        """混合预测管道"""
        # LSTM预测
        scaled_data = self.scaler.fit_transform(df[['current']])
        X = scaled_data[-self.config.lstm_lookback:].reshape(1, -1, 1)
        lstm_pred = self.lstm_model.predict(X)[0]

        # Prophet修正
        prophet_df = pd.DataFrame({
            'ds': df.index,
            'y': df['current']
        })
        self.prophet_model.fit(prophet_df)
        future = self.prophet_model.make_future_dataframe(
            periods=10,
            freq='2S',
            include_history=False
        )
        prophet_pred = self.prophet_model.predict(future)['yhat'].values

        # 融合预测结果
        return (lstm_pred + prophet_pred) / 2

    def dynamic_selling_strategy(self,
                                 current_price: float,
                                 predicted_prices: List[float],
                                 remaining_units: int) -> TradingOrder:
        """动态规划卖单生成器"""
        # 状态矩阵：dp[时间][持仓] = 最大收益
        dp = np.zeros((len(predicted_prices) + 1, remaining_units + 1))
        actions = np.zeros_like(dp, dtype=int)

        # 反向动态规划
        for t in reversed(range(len(predicted_prices))):
            for u in range(remaining_units + 1):
                # 持有收益
                hold_value = dp[t + 1][u]

                # 卖出收益（考虑市场冲击）
                max_sell = min(u, int(1 / self.config.impact_factor))  # 限制最大卖出量
                sell_values = [
                    k * predicted_prices[t] * (1 - self.config.impact_factor * k)
                    + dp[t + 1][u - k]
                    for k in range(1, max_sell + 1)
                ]

                if sell_values:
                    optimal_sell = np.argmax(sell_values) + 1
                    sell_value = sell_values[optimal_sell - 1]
                else:
                    sell_value = hold_value
                    optimal_sell = 0

                dp[t][u] = max(hold_value, sell_value)
                actions[t][u] = optimal_sell

        # 回溯最优路径
        current_units = remaining_units
        optimal_actions = []
        for t in range(len(predicted_prices)):
            action = actions[t][current_units]
            optimal_actions.append(action)
            current_units -= action

        return TradingOrder(
            timestamp=pd.Timestamp.now(),
            action="SELL",
            quantity=int(optimal_actions[0]),
            expected_price=predicted_prices[0],
            predicted_impact=self.config.impact_factor * optimal_actions[0]
        )

    def execute_pipeline(self, raw_data: List[RawDataModel]) -> TradingOrder:
        """完整策略执行管道"""
        print("\n=== 策略执行开始 ===")
        # 数据准备阶段
        df = self.preprocess_data(raw_data)
        print(f"[1/4] 数据预处理完成，共{len(df)}条有效数据")

        # 特征工程
        feature_df = self.generate_features(df)
        print(f"[2/4] 生成{len(feature_df.columns)}个特征")

        # 价格预测
        price_predictions = self.predict_prices(feature_df)
        print(f"[3/4] 生成{len(price_predictions)}步价格预测：{price_predictions[:3]}...")

        # 交易策略
        current_state = {
            'price': df['current'].iloc[-1],
            'remaining': self.config.initial_units
        }
        order = self.dynamic_selling_strategy(
            current_state['price'],
            price_predictions,
            current_state['remaining']
        )
        print(f"[4/4] 策略生成：建议卖出 {order.quantity} 单位")
        return order


# =====================
# 测试用例
# =====================
class TestTradingStrategy(unittest.TestCase):
    """策略模块单元测试"""

    @classmethod
    def setUpClass(cls):
        # 生成测试数据
        cls.sample_data = [
            RawDataModel(
                date="2023-01-01",
                time=f"{h:02d}:{m:02d}:{s:02d}",
                status="T",
                current=100 + np.sin(i / 10),
                turnover=1e6 * (i % 10 + 1),
                high=105,
                low=95,
                change=0.5,
                percent=0.005
            )
            for i, (h, m, s) in enumerate(
                [(9, 30, 0), (9, 30, 2), (9, 30, 4)] * 100  # 300条测试数据
            )
        ]

        # 初始化策略
        cls.strategy = HASEStrategy(StrategyConfig(
            phase_interval=30,
            impact_factor=0.005
        ))

    def test_normal_flow(self):
        """测试正常数据流"""
        order = self.strategy.execute_pipeline(self.sample_data[:200])
        self.assertIsInstance(order, TradingOrder)
        self.assertGreater(order.quantity, 0)

    def test_volatile_market(self):
        """测试高波动市场"""
        volatile_data = self.sample_data.copy()
        for i in range(50, 70):
            volatile_data[i].current *= 1.5
        order = self.strategy.execute_pipeline(volatile_data)
        self.assertLess(order.quantity, 50)  # 预期减少卖出量

    def test_stop_loss(self):
        """测试止损触发"""
        loss_data = self.sample_data.copy()
        for d in loss_data:
            d.current *= 0.9  # 价格下跌10%
        order = self.strategy.execute_pipeline(loss_data)
        self.assertEqual(order.action, "SELL")
        self.assertEqual(order.quantity, 100)  # 预期清仓


if __name__ == "__main__":
    # 示例运行
    print("=== 策略模块演示运行 ===")
    demo_strategy = HASEStrategy(StrategyConfig())
    demo_order = demo_strategy.execute_pipeline(TestTradingStrategy.sample_data)

    print("\n=== 生成交易订单 ===")
    print(f"操作类型: {demo_order.action}")
    print(f"卖出数量: {demo_order.quantity}")
    print(f"预期价格: {demo_order.expected_price:.2f}")
    print(f"市场冲击预测: {demo_order.predicted_impact:.2%}")

    # 执行单元测试
    print("\n=== 执行单元测试 ===")
    unittest.main(argv=[''], exit=False)
