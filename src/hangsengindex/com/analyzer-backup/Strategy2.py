"""
恒生指数交易策略模块
版本：2.1
核心功能：
1. 多策略类型支持（趋势跟踪/均值回归/事件驱动/时间强制）
2. 动态参数优化
3. 智能订单拆分算法
4. 实时仓位管理
5. 风控集成
"""

from datetime import datetime
import numpy as np
from typing import Dict, List, Optional
import logging
from colorama import Fore, Style, init

# 初始化彩色输出和日志
init(autoreset=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HSStrategy")


# ================= 策略配置 =================
class StrategyConfig:
    """策略全局配置"""
    # 基础参数
    INITIAL_UNITS = 100
    MAX_SINGLE_ORDER = 20  # 最大单笔订单量
    BASE_SALE_RATIO = 0.2  # 基础卖出比例
    TIME_DECAY_POWER = 2  # 时间衰减指数

    # 增强参数
    TREND_BOOST = 0.4  # 趋势增强系数
    VOLATILITY_DAMPEN = 0.2  # 波动抑制系数
    LIQUIDITY_RATIO = 0.1  # 流动性保护比例

    # 策略阈值
    TREND_STRONG_THRESHOLD = 0.7  # 强趋势阈值
    VOLATILITY_HIGH_THRESHOLD = 0.03  # 高波动阈值
    TIME_URGENT_THRESHOLD = 0.9  # 时间紧急阈值
    EVENT_DRIVEN_THRESHOLD = 0.7  # 事件驱动阈值 @TODO


# ================= 核心策略引擎 =================
class EnhancedTradingStrategy:
    """增强型交易策略引擎"""

    def __init__(self, config: StrategyConfig = StrategyConfig()):
        """
        初始化策略引擎
        Args:
            config: 策略配置对象
        """
        self.position = config.INITIAL_UNITS
        self.trade_history = []
        self.config = config
        self._last_signal = None

        # 初始化子模块
        self._order_splitter = OrderSplitter(config.MAX_SINGLE_ORDER)
        self._price_optimizer = PriceOptimizer()

    def receive_signal(self, signal: Dict) -> Optional[Dict]:
        """
        接收分析信号并生成交易策略
        Args:
            signal: 包含趋势强度、方向、波动率和时间压力的字典
        Returns:
            Optional[Dict]: 生成的订单或None（无效信号时）
        """
        try:
            self._validate_signal(signal)
            self._last_signal = signal

            # 生成基础订单
            base_qty = self._calculate_base_quantity(signal)
            enhanced_qty = self._enhance_with_strategies(base_qty, signal)
            final_qty = self._apply_risk_adjustment(enhanced_qty, signal)

            # 生成完整订单
            order = self._generate_order(final_qty, signal)
            self._update_position(order)

            logger.info(f"{Fore.GREEN}成功生成订单: {order['quantity']} units")
            return order

        except Exception as e:
            self._handle_error(e)
            return None

    # ----------------- 核心策略方法 -----------------
    def _calculate_base_quantity(self, signal: Dict) -> int:
        """计算基础订单量（含时间衰减）"""
        time_factor = signal.get('time_pressure', 0)
        base = self.position * self.config.BASE_SALE_RATIO
        # 修改为正向时间压力影响
        decay = (time_factor ** (1 / self.config.TIME_DECAY_POWER))
        return max(1, int(base * decay))

    def _enhance_with_strategies(self, base_qty: int, signal: Dict) -> int:
        """应用多种策略增强"""
        qty = base_qty

        # 趋势跟踪策略
        if self._is_strong_trend(signal):
            qty = self._apply_trend_boost(qty, signal)

        # 均值回归策略
        elif self._is_mean_reversion(signal):
            qty = self._apply_mean_reversion(qty, signal)

        # 时间强制策略
        if self._is_time_urgent(signal):
            qty = self._apply_time_urgency(qty)

        return qty

    def _apply_risk_adjustment(self, qty: int, signal: Dict) -> int:
        """风险调整"""
        # 波动率抑制
        if signal.get('volatility', 0) > self.config.VOLATILITY_HIGH_THRESHOLD:
            qty = int(qty * (1 - self.config.VOLATILITY_DAMPEN))

        # 流动性保护
        liquidity_protection = int(self.position * self.config.LIQUIDITY_RATIO)
        return min(qty, self.position - liquidity_protection)

    def _generate_order(self, qty: int, signal: Dict) -> Dict:
        """生成最终订单"""
        return {
            'quantity': self._order_splitter.split(qty),
            'price_strategy': self._price_optimizer.decide_price_type(signal),
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'original_qty': qty,
                'remaining_position': self.position
            }
        }

    # ----------------- 策略判断条件 -----------------
    def _is_strong_trend(self, signal: Dict) -> bool:
        """判断是否强趋势"""
        return abs(signal.get('trend_strength', 0)) > self.config.TREND_STRONG_THRESHOLD

    def _is_mean_reversion(self, signal: Dict) -> bool:
        """判断均值回归条件"""
        # 示例条件：波动率适中且趋势强度低于阈值
        return (0.3 < signal.get('volatility', 0) < 0.5
                and abs(signal.get('trend_strength', 0)) < 0.4)

    def _is_time_urgent(self, signal: Dict) -> bool:
        """判断时间紧急程度"""
        return signal.get('time_pressure', 0) > self.config.TIME_URGENT_THRESHOLD

    def _is_event_driven(self, signal: Dict) -> bool:
        """事件驱动策略价格规则（示例）"""
        return signal.get('news_score', 0) > self.config.EVENT_DRIVEN_THRESHOLD

    # ----------------- 策略应用方法 -----------------
    def _apply_trend_boost(self, qty: int, signal: Dict) -> int:
        """应用趋势增强"""
        direction = signal.get('direction', 0)
        base_boost = 1 + self.config.TREND_BOOST * direction
        # return int(qty * boost)
        """趋势强度超过阈值时，至少保证卖出基础量的1.5倍"""
        return max(int(qty * base_boost), int(qty * 1.5))

    def _apply_mean_reversion(self, qty: int, signal: Dict) -> int:
        """应用均值回归策略"""
        # 示例：反向操作
        return int(qty * 0.8)  # 减少交易量

    def _apply_time_urgency(self, qty: int) -> int:
        """应用时间强制策略"""
        # return min(qty * 2, self.position)
        """时间紧急时强制卖出剩余仓位的30% or qty"""
        return max(qty, min(int(self.position * 0.3), self.position))

    # ----------------- 辅助方法 -----------------
    def _validate_signal(self, signal: Dict):
        """信号验证"""
        required_fields = ['trend_strength', 'direction', 'volatility', 'time_pressure']
        for field in required_fields:
            if field not in signal:
                raise ValueError(f"缺失必要信号字段: {field}")

    def _update_position(self, order: Dict):
        """更新仓位"""
        executed_qty = sum(order['quantity'])
        self.position -= executed_qty
        self.trade_history.append(order)

        logger.info(f"{Fore.BLUE}仓位更新: 本次卖出 {executed_qty} units, 剩余 {self.position} units")

    def _handle_error(self, error: Exception):
        """统一错误处理"""
        logger.error(f"{Fore.RED}策略执行错误: {str(error)}")
        # 此处可添加警报通知


# ================= 子模块实现 =================
class OrderSplitter:
    """智能订单拆分器"""

    def __init__(self, max_single_order: int):
        self.max_single_order = max_single_order

    def split(self, qty: int) -> List[int]:
        """拆分订单（带流动性保护）"""
        if qty <= self.max_single_order:
            return [qty]

        chunks = []
        remaining = qty
        while remaining > 0:
            chunk = min(remaining, self.max_single_order)
            chunks.append(chunk)
            remaining -= chunk

        # 优化拆分模式：最后两单差值不超过20%
        if len(chunks) > 1 and (chunks[-1] / chunks[-2]) < 0.2:
            chunks[-2] += chunks[-1]
            chunks.pop()

        return chunks


class PriceOptimizer:
    """价格策略优化器"""

    def decide_price_type(self, signal: Dict) -> str:
        """决定报价策略"""
        if signal.get('trend_strength', 0) > 0.8:
            return 'aggressive'
        elif signal.get('time_pressure', 0) > 0.9:
            return 'urgent'
        elif signal.get('volatility', 0) > 0.05:
            return 'cautious'
        else:
            return 'normal'


# ================= 模拟交易所接口 =================
class MockExchange:
    """增强型模拟交易所"""

    def __init__(self):
        self.order_book = {
            'bids': [[30000, 100]],
            'asks': [[30010, 50]]
        }

    def execute_order(self, order: Dict) -> Dict:
        """执行订单（带市场影响模拟）"""
        if sum(order['quantity']) == 0:
            raise ValueError("无效订单数量")

        # 模拟市场影响
        impact_factor = 1 - (sum(order['quantity']) / 1000)
        avg_price = self.get_best_bid() * impact_factor

        return {
            'executed_qty': sum(order['quantity']),
            'avg_price': avg_price,
            'timestamp': datetime.now().isoformat()
        }

    def get_best_bid(self) -> float:
        """获取最优买价"""
        return self.order_book['bids'][0][0]


# ================= 单元测试 =================
# 单元测试
import unittest


class EnhancedStrategyTest(unittest.TestCase):
    """增强策略测试套件"""

    def setUp(self):
        self.strategy = EnhancedTradingStrategy()
        self.exchange = MockExchange()

    def test_trend_following(self):
        """测试趋势跟踪策略"""
        signal = {
            'trend_strength': 0.85,
            'direction': 1,
            'volatility': 0.02,
            'time_pressure': 0.3
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order['price_strategy'], 'aggressive')
        self.assertGreater(sum(order['quantity']), 16)

    def test_mean_reversion(self):
        """测试均值回归策略"""
        signal = {
            'trend_strength': 0.35,
            'direction': 0,
            'volatility': 0.4,
            'time_pressure': 0.6
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        print(order)
        self.assertEqual(order['price_strategy'], 'normal')
        self.assertLessEqual(sum(order['quantity']), 16)

    def test_time_urgency(self):
        """测试时间强制策略"""
        signal = {
            'trend_strength': 0.2,
            'direction': 0,
            'volatility': 0.02,
            'time_pressure': 0.95  # 时间压力极大
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order['price_strategy'], 'urgent')
        self.assertGreaterEqual(sum(order['quantity']), 30)

    def test_high_volatility(self):
        """测试高波动场景"""
        signal = {
            'trend_strength': 0.6,
            'direction': 0,
            'volatility': 0.06,
            'time_pressure': 0.5
        }
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order['price_strategy'], 'cautious')
        self.assertLessEqual(sum(order['quantity']), 16)

    def _validate_order(self, order: Dict):
        """订单验证"""
        self.assertIsNotNone(order)
        self.assertIn('quantity', order)
        self.assertIn('price_strategy', order)
        total_qty = sum(order['quantity'])
        self.assertGreater(total_qty, 0)
        self.assertLessEqual(total_qty, self.strategy.config.MAX_SINGLE_ORDER * 3)


# ================= 示例运行 =================
if __name__ == "__main__":
    # 执行单元测试
    print(f"{Fore.CYAN}\n=== 开始策略模块测试 ===")
    unittest.main(argv=[''], exit=False)

    # 实时演示
    print(f"\n{Fore.CYAN}=== 实时策略演示 ===")
    strategy = EnhancedTradingStrategy()
    exchange = MockExchange()

    # 模拟信号流
    demo_signals = [
        {'trend_strength': 0.85, 'direction': 1, 'volatility': 0.02, 'time_pressure': 0.3},
        {'trend_strength': 0.35, 'direction': 0, 'volatility': 0.4, 'time_pressure': 0.6},
        {'trend_strength': 0.2, 'direction': 0, 'volatility': 0.02, 'time_pressure': 0.95},
        {'trend_strength': 0.6, 'direction': 0, 'volatility': 0.06, 'time_pressure': 0.5}
    ]

    for idx, signal in enumerate(demo_signals, 1):
        print(f"\n{Fore.YELLOW}=== 处理第 {idx} 个信号 ===")
        print(f"信号内容: {signal}")

        order = strategy.receive_signal(signal)
        if order:
            result = exchange.execute_order(order)
            print(f"{Fore.GREEN}执行结果: "
                  f"数量={result['executed_qty']} "
                  f"均价={result['avg_price']:.2f}")
            print(f"剩余仓位: {strategy.position}")
        else:
            print(f"{Fore.RED}未生成有效订单")
