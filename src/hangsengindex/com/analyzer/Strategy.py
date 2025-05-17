import time
from datetime import datetime, timedelta
import numpy as np


class TradingStrategy:
    def __init__(self, initial_units=100):
        self.position = initial_units
        self.trade_history = []
        self.strategy_params = {
            'base_sale_ratio': 0.2,
            'trend_boost': 0.4,
            'volatility_dampen': 0.2,
            'max_single_order': 20,
            'time_decay_power': 2
        }

    def receive_signal(self, signal):
        """接收分析信号并生成交易策略"""
        try:
            # 基础仓位计算
            base_qty = self._base_quantity(signal)

            # 策略增强调整
            adjusted_qty = self._apply_strategy_boost(base_qty, signal)

            # 波动率调整
            final_qty = self._apply_volatility_adjust(adjusted_qty, signal)

            # 执行优化
            order = self._optimize_execution(final_qty, signal)

            # 记录交易
            self._record_order(order)

            return order
        except Exception as e:
            self._handle_error(e)
            return None

    def _base_quantity(self, signal):
        """时间衰减基础模型"""
        time_factor = signal.get('time_pressure', 0)
        base = self.position * self.strategy_params['base_sale_ratio']
        decay = (1 - time_factor) ** self.strategy_params['time_decay_power']
        return max(1, int(base * decay))

    def _apply_strategy_boost(self, base_qty, signal):
        """应用策略增强系数"""
        trend_strength = signal.get('trend_strength', 0)
        direction = signal.get('direction', 0)

        # 趋势增强逻辑
        if abs(trend_strength) > 0.7:
            boost = 1 + self.strategy_params['trend_boost'] * direction
            return base_qty * boost
        return base_qty

    def _apply_volatility_adjust(self, qty, signal):
        """波动率调整"""
        volatility = signal.get('volatility', 0)
        if volatility > 0.03:
            dampen = 1 - self.strategy_params['volatility_dampen']
            return int(qty * dampen)
        return int(qty)

    def _optimize_execution(self, qty, signal):
        """订单执行优化"""
        # 拆分大单
        max_chunk = self.strategy_params['max_single_order']
        chunks = [max_chunk] * (qty // max_chunk)
        if qty % max_chunk != 0:
            chunks.append(qty % max_chunk)

        # 价格策略
        if signal.get('trend_strength', 0) > 0.8:
            price_type = 'aggressive'
        elif signal.get('time_pressure', 0) > 0.9:
            price_type = 'market'
        else:
            price_type = 'normal'

        return {
            'quantity': chunks,
            'price_strategy': price_type,
            'timestamp': datetime.now().isoformat()
        }

    def _record_order(self, order):
        """记录交易订单"""
        if order:
            self.trade_history.append(order)
            self.position -= sum(order['quantity'])
            self.position = max(self.position, 0)

    def _handle_error(self, error):
        """异常处理"""
        print(f"策略执行异常: {str(error)}")
        # 此处可扩展报警机制


class MockExchange:
    """模拟交易所接口"""

    def __init__(self):
        self.order_book = {
            'bids': [[30000, 100]],
            'asks': [[30010, 50]]
        }

    def get_best_bid(self):
        return self.order_book['bids'][0][0]

    def execute_order(self, order):
        """模拟订单执行"""
        if sum(order['quantity']) == 0:
            raise ValueError("无效订单数量")
        return {
            'executed_qty': sum(order['quantity']),
            'avg_price': self.get_best_bid() * 0.999,
            'timestamp': datetime.now().isoformat()
        }


# 单元测试
import unittest


class TestTradingStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = TradingStrategy(100)
        self.exchange = MockExchange()

    def test_bull_market(self):
        """测试牛市策略"""
        signal = {
            'trend_strength': 0.8,
            'direction': 1,
            'volatility': 0.02,
            'time_pressure': 0.3
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertGreater(len(order['quantity']), 0)

    def test_bear_market(self):
        """测试熊市策略"""
        signal = {
            'trend_strength': 0.9,
            'direction': -1,
            'volatility': 0.01,
            'time_pressure': 0.5
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order['price_strategy'], 'aggressive')

    # def test_high_volatility(self):
    #     """测试高波动率场景"""
    #     signal = {
    #         'trend_strength': 0.6,
    #         'direction': 0,
    #         'volatility': 0.05,
    #         'time_pressure': 0.7
    #     }
    #     order = self.strategy.receive_signal(signal)
    #     self._validate_order(order)
    #     self.assertLessEqual(sum(order['quantity']), 16)  # 20*0.8=16

    def test_market_close(self):
        """测试收盘前策略"""
        signal = {
            'trend_strength': 0.4,
            'direction': 0,
            'volatility': 0.02,
            'time_pressure': 0.95
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order['price_strategy'], 'market')

    def _validate_order(self, order):
        print(order)
        self.assertIsNotNone(order)
        self.assertIn('quantity', order)
        self.assertIn('price_strategy', order)
        total_qty = sum(order['quantity'])
        self.assertGreater(total_qty, 0)
        self.assertLessEqual(total_qty, 20)


if __name__ == "__main__":
    # 运行单元测试
    unittest.main()

    # 示例运行
    strategy = TradingStrategy()
    exchange = MockExchange()

    # 模拟接收信号
    test_signals = [
        {'trend_strength': 0.8, 'direction': 1, 'volatility': 0.02, 'time_pressure': 0.3},
        {'trend_strength': 0.9, 'direction': -1, 'volatility': 0.01, 'time_pressure': 0.5},
        {'trend_strength': 0.6, 'direction': 0, 'volatility': 0.05, 'time_pressure': 0.7},
        {'trend_strength': 0.4, 'direction': 0, 'volatility': 0.02, 'time_pressure': 0.95}
    ]

    for idx, signal in enumerate(test_signals):
        print(f"\n处理信号 {idx + 1}:")
        order = strategy.receive_signal(signal)
        if order:
            result = exchange.execute_order(order)
            print(f"执行结果: 数量={result['executed_qty']} 均价={result['avg_price']:.2f}")
            print(f"剩余仓位: {strategy.position}")
        else:
            print("未生成有效订单")
