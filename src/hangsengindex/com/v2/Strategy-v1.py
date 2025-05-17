"""
High Frequency Trading Strategy Core Module
Version: 2.1 (Optimized for Local Execution)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List
from datetime import datetime, timedelta
from collections import deque
import random
from tensorflow.keras.models import Sequential  # 修正导入
from tensorflow.keras.layers import LSTM, Dense  # 修正导入


# ==== Pip安装指令 ====
# pip install numpy pandas tensorflow scikit-learn fbprophet

# ====================
# Data Models
# ====================

@dataclass
class MarketData:
    """统一市场数据格式"""
    timestamp: datetime
    index_type: str  # HSI, VHSI, HFSI, HCA
    close: float
    status: str = None
    turnover: float = 0.0


@dataclass
class TradingSignal:
    """交易信号输出"""
    timestamp: datetime
    action: str  # BUY/SELL/HOLD
    quantity: int
    limit_price: float


# ====================
# Strategy Configuration
# ====================

class StrategyConfig:
    """可配置策略参数"""

    def __init__(self):
        # 时间窗口参数
        self.data_window = 300  # 保留5分钟数据（2秒间隔）
        self.prediction_horizon = 30  # 预测未来30步（1分钟）

        # 风险控制
        self.max_position = 100
        self.volatility_threshold = 25.0

        # 模型参数
        self.lstm_units = 32  # 减小模型复杂度
        self.prophet_seasonality = False  # 禁用季节项提升性能


# ====================
# Core Strategy Class
# ====================

class HFTStrategy:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.position = 0
        self.data_buffer = DataBuffer(config)
        self.feature_engine = FeatureEngineer()
        self.predictor = LSTMPredictor(config)
        self.risk_manager = RiskManager(config)

        # 初始化执行状态
        self.last_trade = None
        self.trade_count = 0

    def process_tick(self, data: MarketData) -> TradingSignal:
        """处理单笔市场数据"""
        try:
            # 1. 数据缓存与对齐
            aligned_data = self.data_buffer.update(data)

            # 2. 特征生成（每2秒执行）
            if data.index_type in ['HSI', 'HCA'] and data.timestamp.second % 2 == 0:
                features = self.feature_engine.generate(aligned_data)

                # 3. 波动率检查
                if self.risk_manager.check_volatility(aligned_data):
                    return self._generate_signal('HOLD', 0, 0)

                # 4. 价格预测
                price_pred = self.predictor.predict(features)

                # 5. 生成交易信号
                signal = self._generate_trading_signal(price_pred)

                # 6. 执行限制检查
                if self._check_execution_limits(signal):
                    return signal

            return TradingSignal(data.timestamp, 'HOLD', 0, 0.0)

        except Exception as e:
            print(f"处理异常: {str(e)}")
            return TradingSignal(data.timestamp, 'HOLD', 0, 0.0)

    def _generate_trading_signal(self, pred: float) -> TradingSignal:
        """生成交易信号逻辑"""
        # 简化交易逻辑：预测上涨则买入，下跌则卖出
        current_price = self.data_buffer.current_price()
        if current_price == 0.0:  # 防止除零错误
            return TradingSignal(datetime.now(), 'HOLD', 0, 0.0)
        if pred > current_price * 1.0005:  # 超过0.05%涨幅
            qty = min(10, self.config.max_position - self.position)
            return TradingSignal(
                datetime.now(),
                'BUY',
                qty,
                pred * 0.999  # 限价稍低于预测价
            )
        elif pred < current_price * 0.9995:
            qty = min(10, self.position)
            return TradingSignal(
                datetime.now(),
                'SELL',
                qty,
                pred * 1.001
            )
        return TradingSignal(datetime.now(), 'HOLD', 0, 0.0)

    def _check_execution_limits(self, signal: TradingSignal) -> bool:
        """执行限制检查"""
        # 10分钟内最多交易100次
        if self.trade_count >= 100:
            print("达到最大交易次数限制")
            return False

        # 同一方向交易至少间隔5秒
        if self.last_trade and (datetime.now() - self.last_trade).seconds < 5:
            return False

        return True


# ====================
# Submodules Implementation
# ====================

class DataBuffer:
    """高效数据缓存与对齐"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.hsi_window = deque(maxlen=config.data_window)
        self.hca_window = deque(maxlen=config.data_window)
        self.last_update = {}

    def update(self, data: MarketData) -> Dict[str, float]:
        """更新数据缓存"""
        # 按指数类型存储最新价格
        self.last_update[data.index_type] = data.close

        # 只缓存HSI和HCA的高频数据
        if data.index_type == 'HSI':
            self.hsi_window.append(data.close)
        elif data.index_type == 'HCA':
            self.hca_window.append(data.close)

        return self._get_aligned_data()

    def _get_aligned_data(self) -> Dict[str, float]:
        """获取对齐后的数据"""
        return {
            'HSI': np.array(self.hsi_window),
            'HCA': np.array(self.hca_window),
            'VHSI': self.last_update.get('VHSI', 0.0),
            'HFSI': self.last_update.get('HFSI', 0.0)
        }

    def current_price(self) -> float:
        """获取最新HSI价格"""
        return self.hsi_window[-1] if self.hsi_window else 0.0


class FeatureEngineer:
    """轻量级特征工程"""

    @staticmethod
    def generate(data: Dict[str, float]) -> np.ndarray:
        """生成特征向量"""
        features = []

        # HSI特征
        hsi = data['HSI']
        if len(hsi) >= 10:
            features.extend([
                hsi[-1],  # 最新价
                hsi[-1] - hsi[-5],  # 5步变化
                (hsi[-1] - np.min(hsi[-10:])) / (np.min(hsi[-10:]) + 1e-8),  # 避免除零
                np.std(hsi[-10:])  # 波动率
            ])
        else:
            features.extend([0.0] * 4)

        # 跨市场价差
        hca = data.get('HCA', np.array([]))
        if len(hca) > 0:
            features.append(hsi[-1] - hca[-1] if len(hsi) > 0 else 0.0)
        else:
            features.append(0.0)

        return np.nan_to_num(np.array(features), axis=0)


class LSTMPredictor:
    """轻量化LSTM预测器"""

    def __init__(self, config: StrategyConfig):
        self.feature_size = 5  # 特征维度
        self.model = self._build_model(config)

    def _build_model(self, config) -> Sequential:
        """构建精简LSTM模型"""
        model = Sequential([
            LSTM(config.lstm_units, input_shape=(30, self.feature_size)),
            Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def predict(self, features: np.ndarray) -> float:
        """实时预测"""
        if len(features) < 30:
            return 0.0

        # 转换为LSTM输入格式
        input_data = features[-30:].reshape(1, 30, -1)
        return self.model.predict(input_data, verbose=0)[0][0]


class RiskManager:
    """风险控制模块"""

    def __init__(self, config: StrategyConfig):
        self.volatility_threshold = config.volatility_threshold

    def check_volatility(self, data: Dict) -> bool:
        """波动率检查"""
        vhsi = data.get('VHSI', 0.0)
        if vhsi > self.volatility_threshold:
            print(f"波动率预警: VHSI={vhsi:.1f}")
            return True
        return False


# ====================
# 测试案例
# ====================

def generate_test_data(num=300) -> List[MarketData]:
    """生成测试数据"""
    base_time = datetime(2023, 5, 1, 9, 30)
    test_data = []

    for i in range(num):
        # 生成HSI数据（每2秒）
        test_data.append(MarketData(
            timestamp=base_time + timedelta(seconds=2 * i),
            index_type='HSI',
            close=20000 + 50 * np.sin(i / 10) + random.uniform(-20, 20),
            status='A'
        ))

        # 生成HCA数据（每2秒）
        test_data.append(MarketData(
            timestamp=base_time + timedelta(seconds=2 * i),
            index_type='HCA',
            close=20000 + 50 * np.cos(i / 10) + random.uniform(-20, 20)
        ))

        # 生成VHSI数据（每15秒）
        if i % 7 == 0:
            test_data.append(MarketData(
                timestamp=base_time + timedelta(seconds=15 * (i // 7)),
                index_type='VHSI',
                close=20 + 2 * np.random.randn()
            ))

    return test_data


def test_strategy():
    """策略测试案例"""
    print("=== 启动策略测试 ===")

    # 初始化
    config = StrategyConfig()
    strategy = HFTStrategy(config)
    test_data = generate_test_data()

    # 模拟实时处理
    trade_log = []
    for data in test_data:
        signal = strategy.process_tick(data)
        if signal.action != 'HOLD':
            print(f"[{data.timestamp}] {signal.action} {signal.quantity} @ {signal.limit_price:.1f}")
            trade_log.append(signal)
            strategy.trade_count += 1
            strategy.position += signal.quantity if signal.action == 'BUY' else -signal.quantity
            strategy.last_trade = datetime.now()

    # 结果统计
    print("\n=== 测试结果 ===")
    print(f"总交易次数: {len(trade_log)}")
    print(f"最终持仓: {strategy.position}")
    if len(trade_log) > 1:
        interval = (trade_log[-1].timestamp - trade_log[0].timestamp).total_seconds()
        print(f"平均交易间隔: {interval / len(trade_log):.1f} 秒")


if __name__ == "__main__":
    test_strategy()
