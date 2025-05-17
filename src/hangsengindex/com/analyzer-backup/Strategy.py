"""
恒生指数交易策略模块 - 优化完整版
版本：3.0
核心功能：
1. 多策略协同（趋势跟踪/均值回归/时间强制/事件驱动）
2. 动态参数配置
3. 智能订单拆分
4. 实时仓位管理
5. 风控集成
"""
import unittest
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional
import logging
import numpy as np
from colorama import Fore, Style, init

from src.hangsengindex.com.MarketSignal import MarketSignal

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
    VOLATILITY_HIGH_THRESHOLD = 0.03
    TIME_URGENT_THRESHOLD = 0.9
    MEAN_REVERSION_VOL_RANGE = (0.3, 0.5)  # 均值回归波动率区间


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

        # 初始化子模块
        self._order_splitter = OrderSplitter(config.MAX_SINGLE_ORDER)
        self._price_optimizer = PriceOptimizer()

    def receive_signal(self, signal: MarketSignal) -> Optional[Dict]:
        """
        接收市场信号并生成交易策略
        Args:
            signal: 统一格式的市场信号
        Returns:
            Dict: 生成的订单字典，包含数量、价格策略等信息
        """
        try:
            # 策略类型识别（优先级：趋势 > 时间 > 均值回归）
            strategy_type = self._identify_strategy_type(signal)

            # 生成基础订单量
            base_qty = self._calculate_base_quantity(signal.time_pressure)

            # 策略增强调整
            enhanced_qty = self._apply_strategy_enhance(base_qty, strategy_type, signal)

            # 风险调整
            final_qty = self._apply_risk_adjustment(enhanced_qty, strategy_type, signal)

            # 生成最终订单
            order = self._generate_order(final_qty, strategy_type, signal)
            self._update_position(order)

            # 打印决策日志
            self._log_order_decision(order, signal)
            return order
        except Exception as e:
            logger.error(f"{Fore.RED}策略执行异常: {str(e)}")
            return None

    # ----------------- 核心策略方法 -----------------
    def _identify_strategy_type(self, signal: MarketSignal) -> str:
        """识别主导策略类型（优先级顺序）（优先级：趋势 > 时间 > 均值回归）"""
        if self._is_strong_trend(signal):
            return "trend_following"
        if self._is_time_urgent(signal):
            return "time_urgency"
        if self._is_mean_reversion(signal):
            return "mean_reversion"
        return "default"

    def _calculate_base_quantity(self, time_pressure: float) -> int:
        """计算基础订单量（时间衰减模型）"""
        base = self.position * self.config.BASE_SALE_RATIO
        decay = time_pressure ** (1 / self.config.TIME_DECAY_POWER)
        return max(1, int(base * decay))

    def _apply_strategy_enhance(self, base_qty: int,
                                strategy_type: str,
                                signal: MarketSignal) -> int:
        """根据策略类型增强订单量"""
        if strategy_type == "trend_following":
            return self._apply_trend_enhance(base_qty, signal.direction)
        elif strategy_type == "time_urgency":
            return self._apply_time_urgency()
        elif strategy_type == "mean_reversion":
            return self._apply_mean_reversion(base_qty)
        return base_qty

    def _apply_risk_adjustment(self, qty: int, strategy_type: str, signal: MarketSignal) -> int:
        """风险调整（波动率+流动性保护）"""
        # 时间紧急策略禁用波动率抑制
        # 波动率抑制
        if strategy_type != "time_urgency" and signal.volatility > self.config.VOLATILITY_HIGH_THRESHOLD:
            qty = int(qty * (1 - self.config.VOLATILITY_DAMPEN))

        # 流动性保护
        min_position = int(self.position * self.config.LIQUIDITY_RATIO)
        return min(qty, self.position - min_position)

    def _generate_order(self, qty: int,
                        strategy_type: str,
                        signal: MarketSignal) -> Dict:
        """生成最终订单"""
        return {
            "strategy_type": strategy_type,
            "quantity": self._order_splitter.split(qty),
            "price_strategy": self._price_optimizer.decide_price_type(strategy_type, signal),
            "timestamp": datetime.now().isoformat(),
            "metadata": {
                "original_qty": qty,
                "remaining": self.position
            }
        }

    # ----------------- 策略判断条件 -----------------
    def _is_strong_trend(self, signal: MarketSignal) -> bool:
        """强趋势条件"""
        return abs(signal.trend_strength) > self.config.TREND_STRONG_THRESHOLD

    def _is_time_urgent(self, signal: MarketSignal) -> bool:
        """时间紧急条件"""
        return signal.time_pressure > self.config.TIME_URGENT_THRESHOLD

    def _is_mean_reversion(self, signal: MarketSignal) -> bool:
        """均值回归条件"""
        low, high = self.config.MEAN_REVERSION_VOL_RANGE
        return (low < signal.volatility < high) and (abs(signal.trend_strength) < 0.4)

    # ----------------- 策略增强方法 -----------------
    def _apply_trend_enhance(self, base_qty: int, direction: int) -> int:
        """趋势增强（至少1.5倍基础量）"""
        boost = 1 + self.config.TREND_BOOST * direction
        return max(int(base_qty * boost), int(base_qty * 1.5))

    def _apply_time_urgency(self) -> int:
        """时间强制策略（卖出剩余30%）"""
        return min(int(self.position * 0.3), self.position)

    def _apply_mean_reversion(self, base_qty: int) -> int:
        """均值回归策略（减少交易量）"""
        return int(base_qty * 0.8)

    # ----------------- 辅助方法 -----------------
    def _update_position(self, order: Dict):
        """更新仓位并记录交易"""
        executed_qty = sum(order["quantity"])
        self.position -= executed_qty
        self.trade_history.append(order)
        logger.info(f"{Fore.BLUE}仓位更新: 卖出 {executed_qty} units, 剩余 {self.position}")

    def _log_order_decision(self, order: Dict, signal: MarketSignal):
        """打印策略决策日志"""
        color = Fore.GREEN if order["quantity"] else Fore.YELLOW
        msg = (
            f"\n{Fore.CYAN}=== 策略决策 [{signal.timestamp}] ==={Style.RESET_ALL}\n"
            f"{color}策略类型: {order['strategy_type'].upper()}\n"
            f"价格策略: {order['price_strategy']}\n"
            f"订单数量: {sum(order['quantity']):>4d} units\n"
            f"信号强度: {signal.strength:.2f} | 置信度: {signal.confidence:.2f}"
        )
        print(msg)


# ================= 子模块实现 =================
class OrderSplitter:
    """智能订单拆分器"""

    def __init__(self, max_order: int):
        self.max_order = max_order

    def split(self, qty: int) -> List[int]:
        """拆分大额订单"""
        if qty <= self.max_order:
            return [qty]

        chunks = []
        remaining = qty
        while remaining > 0:
            chunk = min(remaining, self.max_order)
            chunks.append(chunk)
            remaining -= chunk

        # 合并最后的小额订单（小于max_order的20%）
        if len(chunks) > 1 and (chunks[-1] / self.max_order) < 0.2:
            chunks[-2] += chunks[-1]
            chunks.pop()

        return chunks


class PriceOptimizer:
    """价格策略优化器（策略感知）"""

    def decide_price_type(self, strategy_type: str, signal: MarketSignal) -> str:
        """根据策略类型决定价格策略"""
        strategy_rules = {
            "trend_following": self._trend_price,
            "mean_reversion": self._mean_reversion_price,
            "time_urgency": self._time_urgency_price,
            "default": self._default_price
        }
        return strategy_rules[strategy_type](signal)

    def _trend_price(self, signal: MarketSignal) -> str:
        """趋势跟踪定价"""
        return "aggressive" if signal.volatility < 0.05 else "optimistic"

    def _mean_reversion_price(self, signal: MarketSignal) -> str:
        """均值回归定价"""
        return "normal"

    def _time_urgency_price(self, signal: MarketSignal) -> str:
        """时间紧急定价"""
        return "urgent"

    def _default_price(self, signal: MarketSignal) -> str:
        """默认定价"""
        return "cautious" if signal.volatility > 0.05 else "normal"


# ================= 模拟交易所接口 =================
class MockExchange:
    """模拟交易所（带市场冲击模型）"""

    def __init__(self):
        self.order_book = {
            "bids": [[30000, 100]],
            "asks": [[30010, 50]]
        }

    def execute_order(self, order: Dict) -> Dict:
        """执行订单并返回结果"""
        total_qty = sum(order["quantity"])
        if total_qty <= 0:
            raise ValueError("无效订单数量")

        # 计算市场冲击（成交量越大价格越差）
        impact = 1 - (total_qty / 1000)
        avg_price = self.get_best_bid() * impact

        return {
            "executed_qty": total_qty,
            "avg_price": round(avg_price, 2),
            "timestamp": datetime.now().isoformat()
        }

    def get_best_bid(self) -> float:
        """获取最优买价"""
        return self.order_book["bids"][0][0]


# ================= 单元测试 =================
class StrategyModuleTest(unittest.TestCase):
    """策略模块测试套件"""

    def setUp(self):
        self.strategy = EnhancedTradingStrategy()
        self.exchange = MockExchange()

    def test_trend_following(self):
        """测试趋势跟踪策略"""
        signal = MarketSignal(
            direction=1,
            trend_strength=0.8,
            volatility=0.03,
            time_pressure=0.3
        )
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order["price_strategy"], "aggressive")
        self.assertGreaterEqual(sum(order["quantity"]), 15)

    def test_mean_reversion(self):
        """测试均值回归策略"""
        signal = MarketSignal(
            direction=0,
            trend_strength=0.3,
            volatility=0.4,
            time_pressure=0.5
        )
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order["price_strategy"], "normal")
        self.assertLessEqual(sum(order["quantity"]), 16)

    def test_time_urgency(self):
        """测试时间强制策略"""
        signal = MarketSignal(
            direction=0,
            trend_strength=0.2,
            volatility=0.1,
            time_pressure=0.95
        )
        order = self.strategy.receive_signal(signal)
        self._validate_order(order)
        self.assertEqual(order["price_strategy"], "urgent")
        self.assertGreaterEqual(sum(order["quantity"]), 30)

    def _validate_order(self, order: Dict):
        """通用订单验证"""
        self.assertIsNotNone(order)
        self.assertIn("quantity", order)
        self.assertIn("price_strategy", order)
        total = sum(order["quantity"])
        self.assertGreater(total, 0)
        self.assertLessEqual(total, self.strategy.config.MAX_SINGLE_ORDER * 3)


# ================= 示例运行 =================
if __name__ == "__main__":
    # 执行单元测试
    print(f"{Fore.CYAN}\n=== 启动策略模块测试 ===")
    unittest.main(argv=[''], exit=False)

    # 实时演示
    print(f"\n{Fore.CYAN}=== 实时交易模拟 ===")
    strategy = EnhancedTradingStrategy()
    exchange = MockExchange()

    # 模拟信号序列
    test_signals = [
        MarketSignal(direction=1, trend_strength=0.8, volatility=0.03, time_pressure=0.3),
        MarketSignal(direction=0, trend_strength=0.3, volatility=0.4, time_pressure=0.5),
        MarketSignal(direction=0, trend_strength=0.2, volatility=0.1, time_pressure=0.95)
    ]

    for idx, signal in enumerate(test_signals, 1):
        print(f"\n{Fore.YELLOW}>>> 处理第{idx}个信号 <<<")
        order = strategy.receive_signal(signal)
        if order:
            result = exchange.execute_order(order)
            print(f"{Fore.GREEN}执行结果: "
                  f"数量={result['executed_qty']} 均价={result['avg_price']}")
            print(f"剩余仓位: {strategy.position}{Style.RESET_ALL}")
        else:
            print(f"{Fore.RED}未生成有效订单")
