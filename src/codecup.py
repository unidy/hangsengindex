"""
智能交易系统核心模块
组件版本：1.2
功能包含：LSTM预测、Prophet修正、异常检测、强化学习策略
"""

# ----------------------
# 基础模块导入
# ----------------------
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from prophet import Prophet
from xgboost import XGBClassifier
from ta.momentum import RSIIndicator
from ta.trend import MACD
import warnings

warnings.filterwarnings('ignore')


# ----------------------
# 数据预处理模块
# ----------------------
class DataPreprocessor:
    """多频数据对齐与清洗处理器"""

    def __init__(self, base_freq='2S'):
        self.base_freq = base_freq
        self.holidays = self._load_holidays()

    def _load_holidays(self):
        """加载假期日历（示例数据）"""
        return pd.to_datetime(['2023-01-01', '2023-01-22'])

    def process(self, raw_data):
        """
        输入:
            raw_data - 包含多市场原始数据的字典
        输出:
            对齐后的DataFrame
        """
        # 生成统一时间轴
        start_time = min(df.index.min() for df in raw_data.values())
        end_time = max(df.index.max() for df in raw_data.values())
        full_index = pd.date_range(start=start_time, end=end_time, freq=self.base_freq)

        # 对齐各市场数据
        aligned_data = {}
        for market, df in raw_data.items():
            # 过滤假期数据
            df = df[~df.index.normalize().isin(self.holidays)]
            # 重新采样
            aligned = df.resample(self.base_freq).asfreq()
            # 三次样条插值
            aligned = aligned.interpolate(method='cubic')
            aligned_data[market] = aligned.reindex(full_index, method='ffill')

        # 合并数据集
        merged_df = pd.concat(aligned_data.values(), axis=1, keys=aligned_data.keys())
        return merged_df.dropna()


# ----------------------
# 特征工程模块
# ----------------------
class FeatureEngineer:
    """生成技术指标与统计特征"""

    def __init__(self):
        self.config = {
            'rsi_window': 14,
            'macd_params': (12, 26, 9),
            'volatility_window': 30
        }

    def transform(self, df):
        """生成特征矩阵"""
        features = df.copy()

        # 基础技术指标
        features['rsi'] = RSIIndicator(df['HSI']['current'],
                                       window=self.config['rsi_window']).rsi()
        macd = MACD(df['HSI']['current'],
                    *self.config['macd_params'])
        features['macd'] = macd.macd_diff()

        # 波动率特征
        features['volatility'] = (
                df['HSI']['high'] - df['HSI']['low']
        ).rolling(self.config['volatility_window']).mean()

        # 成交量特征
        if 'turnover' in df['HSI']:
            features['volume_ratio'] = (
                    df['HSI']['turnover'] /
                    df['HSI']['turnover'].rolling(300).mean()
            )

        return features.dropna()


# ----------------------
# LSTM预测模块
# ----------------------
class LSTMPredictor(nn.Module):
    """LSTM时序预测模型"""

    def __init__(self, input_dim=5, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden_dim, 4)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        return self.fc(attn_out[:, -1, :])

    def predict(self, data_window):
        """输入: [batch, seq_len, features]"""
        self.eval()
        with torch.no_grad():
            return self(torch.Tensor(data_window)).item()


# ----------------------
# Prophet修正模块
# ----------------------
class ProphetCorrector:
    """周期模式修正组件"""

    def __init__(self):
        self.model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=True,
            changepoint_prior_scale=0.15
        )

    def fit(self, df):
        """输入需包含ds和y列"""
        train_df = df.reset_index().rename(columns={'index': 'ds', 'current': 'y'})
        self.model.fit(train_df[['ds', 'y']])

    def correct(self, lstm_pred, forecast_horizon=180):
        """生成修正因子"""
        future = self.model.make_future_dataframe(
            periods=forecast_horizon,
            freq='2S'
        )
        forecast = self.model.predict(future)
        correction = forecast['trend'].pct_change().iloc[-1]
        return lstm_pred * (1 + 0.3 * correction)


# ----------------------
# 异常检测模块
# ----------------------
class AnomalyDetector:
    """基于XGBoost的异常交易检测"""

    def __init__(self):
        self.model = XGBClassifier(
            max_depth=5,
            learning_rate=0.1,
            n_estimators=100
        )
        self.features = [
            'price_change_5s',
            'volume_spike',
            'macd_divergence'
        ]

    def train(self, X, y):
        self.model.fit(X[self.features], y)

    def detect(self, current_features):
        proba = self.model.predict_proba([current_features])[0][1]
        return proba > 0.7


# ----------------------
# 强化学习策略模块
# ----------------------
class TradingStrategy:
    """Q-Learning策略优化器"""

    def __init__(self, state_dim=6, action_dim=5):
        self.q_table = np.random.uniform(
            low=-1, high=1,
            size=(state_dim, action_dim)
        )
        self.alpha = 0.1
        self.gamma = 0.9

    def get_action(self, state):
        return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state):
        target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])


# ----------------------
# 订单生成模块
# ----------------------
class OrderGenerator:
    """动态订单生成器"""

    def __init__(self, total_units=100):
        self.remaining = total_units
        self.time_left = 600  # 10分钟

    def generate_order(self, pred_price, strategy_action):
        """
        输入:
            pred_price - 预测价格
            strategy_action - 策略强度等级(0-4)
        输出:
            订单字典
        """
        urgency = strategy_action / 4
        units = min(self.remaining,
                    int(self.remaining * urgency * 0.5))

        # 更新状态
        self.remaining -= units
        self.time_left -= 2  # 假设每2秒决策一次

        return {
            'action': 'SELL',
            'units': units,
            'price': pred_price * (1 - 0.0001 * units)
        }


# ----------------------
# 测试用例
# ----------------------
if __name__ == "__main__":
    print("=== 开始系统测试 ===")

    # 模拟测试数据
    dates = pd.date_range('2023-01-01 15:00', periods=300, freq='2S')
    hsi_data = pd.DataFrame({
        'current': np.cumsum(np.random.normal(0, 0.1, 300)) + 8000,
        'high': np.random.normal(0.2, 0.05, 300) + 8000,
        'low': np.random.normal(-0.1, 0.05, 300) + 8000,
        'turnover': np.abs(np.random.normal(1e8, 1e7, 300))
    }, index=dates)

    vhsi_data = pd.DataFrame({
        'current': np.abs(np.random.normal(15, 2, 20))
    }, index=pd.date_range('2023-01-01 15:00', periods=20, freq='15S'))

    raw_data = {'HSI': hsi_data, 'VHSI': vhsi_data}

    # 数据预处理测试
    print("\n[测试] 数据预处理...")
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.process(raw_data)
    print(f"处理后数据形状: {processed_data.shape}")
    print("前5行数据:\n", processed_data.head())

    # 特征工程测试
    print("\n[测试] 特征生成...")
    fe = FeatureEngineer()
    features = fe.transform(processed_data)
    print("生成特征列表:", features.columns.tolist())

    # LSTM预测测试
    print("\n[测试] LSTM预测...")
    lstm_model = LSTMPredictor()
    sample_window = np.random.randn(1, 30, 5)  # 5个特征，30时间步
    prediction = lstm_model.predict(sample_window)
    print(f"预测价格: {prediction:.2f}")

    # 系统集成测试
    print("\n[测试] 完整工作流...")
    # 初始化组件
    detector = AnomalyDetector()
    prophet = ProphetCorrector()
    strategy = TradingStrategy()
    order_gen = OrderGenerator()

    # 模拟实时数据流
    for i in range(0, 300, 30):
        window_data = processed_data.iloc[i:i + 30]

        # LSTM预测
        lstm_pred = lstm_model.predict(window_data.values.reshape(1, 30, -1))

        # Prophet修正
        prophet.fit(window_data['HSI']['current'].resample('1T').mean().ffill())
        corrected_pred = prophet.correct(lstm_pred)

        # 异常检测
        current_features = {
            'price_change_5s': window_data['current'].pct_change(5)[-1],
            'volume_spike': window_data['turnover'][-1] / window_data['turnover'].mean(),
            'macd_divergence': window_data['macd'][-1] - window_data['macd'].mean()
        }
        is_anomaly = detector.detect(current_features)

        # 融合预测
        final_pred = corrected_pred * 0.7 + lstm_pred * 0.3

        # 生成交易指令
        action = strategy.get_action(2)  # 示例状态
        order = order_gen.generate_order(final_pred, action)

        print(f"\n时间: {window_data.index[-1]}")
        print(f"预测价格: {final_pred:.2f} | 异常状态: {is_anomaly}")
        print(f"交易指令: {order}")

    print("\n=== 测试完成 ===")
