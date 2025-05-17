import unittest

import pandas as pd
import numpy as np
from pydantic import BaseModel
from typing import List, Dict
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings

warnings.filterwarnings("ignore")


# =====================
# 数据模型定义
# =====================
class MarketData(BaseModel):
    timestamp: pd.Timestamp
    hsi: float
    hsfi: float
    vhsi: float
    hscat100: float
    hsi_turnover: float
    hscat_turnover: float


class StrategyConfig(BaseModel):
    initial_units: int = 100
    lookback_window: int = 300  # 5分钟历史数据 (300*2秒)
    max_holding: int = 600  # 10分钟(600秒)
    risk_levels: Dict[str, float] = {
        'volatility_threshold': 0.15,
        'correlation_threshold': 0.7
    }


# =====================
# 多源数据处理模块
# =====================
class DataIntegrator:
    """整合四类市场数据并进行对齐"""

    def __init__(self):
        self.freq = '2S'
        self.data_buffer = pd.DataFrame()

    def add_data(self, raw_data: pd.DataFrame):
        """处理原始数据流"""
        # 统一时间戳
        raw_data['timestamp'] = pd.to_datetime(raw_data['date'] + ' ' + raw_data['time'])

        # 按指数类型分类
        hsi = raw_data[raw_data['symbol'] == 'HSI'][['timestamp', 'current', 'turnover']]
        hsfi = raw_data[raw_data['symbol'] == 'HSFI'][['timestamp', 'current']]
        vhsi = raw_data[raw_data['symbol'] == 'VHSI'][['timestamp', 'current']]
        hscat = raw_data[raw_data['symbol'] == 'HSCAT100'][['timestamp', 'current', 'turnover']]

        # 对齐时间轴
        aligned_data = pd.DataFrame(index=pd.date_range(
            start=raw_data['timestamp'].min(),
            end=raw_data['timestamp'].max(),
            freq=self.freq
        ))

        # 合并数据（不同频率处理）
        aligned_data = aligned_data.merge(
            hsi.set_index('timestamp')['current'].rename('hsi'),
            left_index=True, right_index=True, how='left'
        ).merge(
            hsfi.set_index('timestamp')['current'].rename('hsfi').resample(self.freq).ffill(),
            left_index=True, right_index=True, how='left'
        ).merge(
            vhsi.set_index('timestamp')['current'].rename('vhsi').resample(self.freq).ffill(),
            left_index=True, right_index=True, how='left'
        ).merge(
            hscat.set_index('timestamp')['current'].rename('hscat100'),
            left_index=True, right_index=True, how='left'
        ).ffill()

        # 合并成交量（仅HSI和HSCAT）
        aligned_data['hsi_turnover'] = hsi.set_index('timestamp')['turnover'].resample(self.freq).sum()
        aligned_data['hscat_turnover'] = hscat.set_index('timestamp')['turnover'].resample(self.freq).sum()

        self.data_buffer = pd.concat([self.data_buffer, aligned_data]).last('600S')


# =====================
# 特征工程模块
# =====================
class FeatureGenerator:
    """生成多维度市场特征"""

    @staticmethod
    def create_features(data: pd.DataFrame) -> pd.DataFrame:
        # 基础价格特征
        data['hsi_ret_5s'] = data['hsi'].pct_change(5)
        data['hsi_ret_30s'] = data['hsi'].pct_change(30)

        # 期货溢价率
        data['futures_premium'] = (data['hsfi'] - data['hsi']) / data['hsi']

        # 跨市场相关度
        data['cross_corr_1m'] = data['hsi'].rolling(30).corr(data['hscat100'])

        # 波动率特征
        data['vhsi_change'] = data['vhsi'].pct_change()
        data['vol_regime'] = np.where(data['vhsi'] > 25, 2,  # 高波动
                                      np.where(data['vhsi'] > 20, 1, 0))  # 低波动

        # 量价背离指标
        data['hsi_volume_div'] = data['hsi_ret_5s'] * data['hsi_turnover'].pct_change()
        data['hscat_volume_div'] = data['hscat100'].pct_change() * data['hscat_turnover'].pct_change()

        # 市场情绪指标
        data['pressure_index'] = (
                (data['hsi'] - data['hsi'].rolling(30).min()) /
                (data['hsi'].rolling(30).max() - data['hsi'].rolling(30).min())
        )
        return data.dropna()


# =====================
# 混合预测模型
# =====================
class HybridPredictor:
    """融合统计模型与机器学习"""

    def __init__(self, config: StrategyConfig):
        self.scaler = MinMaxScaler()
        self.config = config
        self.gb_model = GradientBoostingRegressor(n_estimators=100)
        self.sarima_models = {}

    def train(self, data: pd.DataFrame):
        # 数据标准化
        scaled_data = self.scaler.fit_transform(data)

        # 训练GBDT模型
        X = scaled_data[:-1]
        y = scaled_data[1:, 0]  # 预测HSI下一期
        self.gb_model.fit(X, y)

        # 训练SARIMA模型
        for col in ['hsi', 'hsfi', 'vhsi']:
            model = SARIMAX(data[col], order=(2, 1, 2), seasonal_order=(1, 1, 1, 30))
            self.sarima_models[col] = model.fit(disp=False)

    def predict(self, data: pd.DataFrame) -> Dict[str, float]:
        # GBDT预测
        scaled_input = self.scaler.transform(data.tail(1))
        gb_pred = self.gb_model.predict(scaled_input)[0]

        # SARIMA预测
        sarima_preds = {}
        for col, model in self.sarima_models.items():
            sarima_preds[col] = model.forecast(steps=1)[0]

        # 融合预测结果
        final_pred = {
            'hsi': gb_pred * 0.7 + sarima_preds['hsi'] * 0.3,
            'hsfi': sarima_preds['hsfi'],
            'vhsi': sarima_preds['vhsi']
        }
        return final_pred


# =====================
# 交易策略引擎
# =====================
class TradingEngine:
    """多因子驱动交易策略"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.position = config.initial_units
        self.integrator = DataIntegrator()
        self.feature_gen = FeatureGenerator()
        self.predictor = HybridPredictor(config)

    def update_market_data(self, raw_data: pd.DataFrame):
        """更新市场数据流"""
        self.integrator.add_data(raw_data)
        processed_data = self.feature_gen.create_features(self.integrator.data_buffer)
        return processed_data

    def generate_signal(self, data: pd.DataFrame) -> dict:
        """生成交易信号"""
        # 市场状态分析
        volatility_alert = data['vhsi'].iloc[-1] > self.config.risk_levels['volatility_threshold']
        correlation_alert = data['cross_corr_1m'].iloc[-1] < self.config.risk_levels['correlation_threshold']

        # 预测未来价格
        predictions = self.predictor.predict(data)

        # 多因子决策逻辑
        if volatility_alert or correlation_alert:
            return self._defensive_strategy(data, predictions)
        else:
            return self._aggressive_strategy(data, predictions)

    def _aggressive_strategy(self, data, pred):
        """积极策略：趋势跟踪"""
        recent_trend = data['hsi'].diff(30).iloc[-1]
        futures_lead = (pred['hsfi'] - data['hsi'].iloc[-1]) / data['hsi'].iloc[-1]

        if recent_trend > 0 and futures_lead > 0.001:
            return {'action': 'HOLD', 'reason': 'Uptrend confirmed'}
        else:
            sell_qty = min(self.position, int(self.position * 0.1))
            self.position -= sell_qty
            return {'action': 'SELL', 'quantity': sell_qty}

    def _defensive_strategy(self, data, pred):
        """防御策略：波动率控制"""
        max_sell = int(self.position * (1 - data['vhsi'].iloc[-1] / 50))
        sell_qty = min(max_sell, int(self.position * 0.2))
        self.position -= sell_qty
        return {'action': 'SELL', 'quantity': sell_qty}


# =====================
# 测试用例
# =====================
class TestTradingSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 生成测试数据
        date_range = pd.date_range('2023-01-01', periods=300, freq='2S')
        cls.sample_data = pd.DataFrame({
            'date': [d.strftime('%Y-%m-%d') for d in date_range],
            'time': [d.strftime('%H:%M:%S') for d in date_range],
            'symbol': ['HSI'] * 150 + ['HSFI'] * 50 + ['VHSI'] * 50 + ['HSCAT100'] * 50,
            'current': np.concatenate([
                np.sin(np.linspace(0, 10, 150)) * 100 + 20000,  # HSI
                np.sin(np.linspace(0, 9.5, 50)) * 100 + 20100,  # HSFI
                np.abs(np.random.normal(20, 5, 50)),  # VHSI
                np.cos(np.linspace(0, 8, 50)) * 100 + 5000  # HSCAT
            ]),
            'turnover': np.random.randint(1e9, 1e10, 300)
        })

        # 初始化系统
        cls.engine = TradingEngine(StrategyConfig())

    def test_data_integration(self):
        processed = self.engine.update_market_data(self.sample_data)
        self.assertIn('futures_premium', processed.columns)

    def test_volatility_scenario(self):
        # 注入高波动数据
        volatile_data = self.sample_data.copy()
        volatile_data.loc[volatile_data['symbol'] == 'VHSI', 'current'] = 35
        self.engine.update_market_data(volatile_data)
        signal = self.engine.generate_signal(self.engine.integrator.data_buffer)
        self.assertLess(signal['quantity'], 20)

    def test_correlation_breakdown(self):
        # 制造相关性破裂
        corrupt_data = self.sample_data.copy()
        hscat_values = corrupt_data[corrupt_data['symbol'] == 'HSCAT100']['current']
        corrupt_data.loc[corrupt_data['symbol'] == 'HSCAT100', 'current'] = hscat_values[::-1].values
        self.engine.update_market_data(corrupt_data)
        signal = self.engine.generate_signal(self.engine.integrator.data_buffer)
        self.assertEqual(signal['action'], 'SELL')


if __name__ == "__main__":
    # 初始化交易系统
    engine = TradingEngine(StrategyConfig())

    # 模拟实时数据流
    for chunk in pd.read_csv("market_data.csv", chunksize=100):
        processed_data = engine.update_market_data(chunk)
        signal = engine.generate_signal(processed_data)

        print(f"\n[{pd.Timestamp.now()}] 交易信号生成")
        print(f"当前持仓: {engine.position} 单位")
        print(f"操作建议: {signal['action']} {signal.get('quantity', 0)}")
        print(f"决策依据: {signal.get('reason', '')}")

    # 运行测试
    unittest.main(argv=[''], exit=False)
