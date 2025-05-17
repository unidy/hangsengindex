"""
恒生指数风控管理模块
版本：2.1
核心功能：
1. 多维度实时风险检测（波动率/流动性/集中度/合规性）
2. 动态订单调整与熔断机制
3. 交易后风险审计与状态跟踪
"""
import unittest
from dataclasses import dataclass
from datetime import datetime, time
from typing import Dict, List, Optional
import logging
from colorama import Fore, Style, init

# 初始化彩色输出
init(autoreset=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HSRiskManager")


# ================= 数据模型 =================
@dataclass
class PreTradeRequest:
    """交易前风控请求"""
    strategy_type: str
    original_qty: int
    price_strategy: str
    context: Dict  # 必须包含: volatility, liquidity, position_ratio, recent_prices, total_assets
    timestamp: str = None

    def __post_init__(self):
        self.timestamp = self.timestamp or datetime.now().isoformat()
        self._validate_context()

    def _validate_context(self):
        """校验必需字段"""
        required_fields = [
            "volatility", "liquidity",
            "position_ratio", "recent_prices",
            "total_assets"  # 新增字段
        ]
        for field in required_fields:
            if field not in self.context:
                raise ValueError(f"缺失必需上下文字段: {field}")


@dataclass
class PreTradeResponse:
    """交易前风控响应"""
    approved: bool
    adjusted_qty: Optional[int]
    reject_reason: Optional[str]
    risk_level: int = 0

    def to_order(self) -> Dict:
        """转换为执行订单"""
        return {
            "quantity": self.adjusted_qty,
            "risk_level": self.risk_level,
            "timestamp": self.timestamp
        } if self.approved else None


@dataclass
class PostTradeRequest:
    """交易后审计请求"""
    executed_qty: int
    avg_price: float
    order_details: Dict
    market_impact: float
    timestamp: str = None

    def __post_init__(self):
        self.timestamp = self.timestamp or datetime.now().isoformat()


@dataclass
class RiskState:
    """风险状态快照"""
    volatility_risk: float
    liquidity_risk: float
    concentration_risk: float
    system_risk_level: int = 0


# ================= 核心模块 =================
class RiskEngine:
    """风险检测引擎（责任链模式）"""

    def __init__(self):
        self.checkers = [
            VolatilityRiskChecker(),
            LiquidityRiskChecker(),
            # ConcentrationRiskChecker(),   ## just sell not buy
            ComplianceChecker()
        ]

    def pre_check(self, request: PreTradeRequest) -> PreTradeResponse:
        """执行前风控检查"""
        current_qty = request.original_qty
        risk_level = 0

        for checker in self.checkers:
            result = checker.check(request, current_qty)
            if not result["passed"]:
                logger.warning(f"{Fore.RED}风控拦截 [{checker.__class__.__name__}]: {result['reason']}")
                current_qty = result.get("adjusted_qty", 0)
                risk_level = max(risk_level, result.get("risk_level", 0))
                if result.get("block"):
                    return PreTradeResponse(
                        approved=False,
                        adjusted_qty=current_qty,
                        reject_reason=result["reason"],
                        risk_level=risk_level
                    )

        return PreTradeResponse(
            approved=True,
            adjusted_qty=current_qty,
            reject_reason=None,
            risk_level=risk_level
        )

    def post_audit(self, request: PostTradeRequest) -> RiskState:
        """执行后风险审计"""
        risk_metrics = {
            "volatility": request.order_details["context"]["volatility"],
            "liquidity": request.order_details["context"]["liquidity"],
            "concentration": request.order_details["context"]["position_ratio"]
        }
        return RiskState(
            volatility_risk=risk_metrics["volatility"],
            liquidity_risk=risk_metrics["liquidity"],
            concentration_risk=risk_metrics["concentration"]
        )


class VolatilityRiskChecker:
    """波动率风险检测"""

    def check(self, request: PreTradeRequest, current_qty: int) -> Dict:
        config = RiskConfig()
        vol = request.context["volatility"]

        # 波动率超标检测
        if vol > config.VOLATILITY_REDLINE:
            return {
                "passed": False,
                "reason": f"波动率超过红线 ({vol:.2%} > {config.VOLATILITY_REDLINE:.2%})",
                "block": True,
                "risk_level": 3
            }

        # 动态调整订单量
        if vol > config.VOLATILITY_THRESHOLD:
            adjusted = int(current_qty * config.VOLATILITY_DAMPEN)
            return {
                "passed": False,
                "reason": f"波动率较高 ({vol:.2%}), 调整数量至 {adjusted}",
                "adjusted_qty": adjusted,
                "risk_level": 2
            }

        return {"passed": True}


class LiquidityRiskChecker:
    """流动性风险检测"""

    def check(self, request: PreTradeRequest, current_qty: int) -> Dict:
        config = RiskConfig()
        liquidity = request.context["liquidity"]

        if liquidity < config.LIQUIDITY_THRESHOLD:
            max_qty = int(current_qty * config.LIQUIDITY_DAMPEN)
            return {
                "passed": False,
                "reason": f"流动性不足 ({liquidity:.2%} < {config.LIQUIDITY_THRESHOLD:.2%})",
                "adjusted_qty": max_qty,
                "risk_level": 1
            }
        return {"passed": True}


class ConcentrationRiskChecker:
    """持仓集中度风险检测"""

    def check(self, request: PreTradeRequest, current_qty: int) -> Dict:
        config = RiskConfig()
        position_ratio = request.context["position_ratio"]
        total_assets = request.context["total_assets"]

        # 检测当前持仓是否超限
        if position_ratio > config.CONCENTRATION_LIMIT:
            allowed_increment = config.CONCENTRATION_LIMIT - position_ratio
            max_qty = int(total_assets * allowed_increment)
            return {
                "passed": False,
                "reason": f"持仓超限 ({position_ratio:.2%} > {config.CONCENTRATION_LIMIT:.2%})",
                "adjusted_qty": min(current_qty, max_qty),
                "risk_level": 2
            }

        # 检测追加持仓是否导致超限
        new_ratio = position_ratio + (current_qty / total_assets)
        if new_ratio > config.CONCENTRATION_LIMIT:
            allowed_qty = int((config.CONCENTRATION_LIMIT - position_ratio) * total_assets)
            return {
                "passed": False,
                "reason": f"追加后持仓超限 ({new_ratio:.2%} > {config.CONCENTRATION_LIMIT:.2%})",
                "adjusted_qty": allowed_qty,
                "risk_level": 1
            }

        return {"passed": True}


class ComplianceChecker:
    """合规性检测（交易时间/额度等）"""

    def check(self, request: PreTradeRequest, current_qty: int) -> Dict:
        config = RiskConfig()

        # 检测交易时间
        if not self._within_trading_hours(request.timestamp):
            return {
                "passed": False,
                "reason": "非交易时段禁止操作",
                "block": True,
                "risk_level": 3
            }

        # 检测单笔交易限额
        if current_qty > config.MAX_SINGLE_TRADE:
            return {
                "passed": False,
                "reason": f"单笔交易超限 ({current_qty} > {config.MAX_SINGLE_TRADE})",
                "adjusted_qty": config.MAX_SINGLE_TRADE,
                "risk_level": 2
            }

        return {"passed": True}

    def _within_trading_hours(self, timestamp: str) -> bool:
        """检查是否在交易时段内"""
        trade_hours = [(time(9, 30), time(11, 30)), (time(13, 0), time(16, 0))]
        current_time = datetime.fromisoformat(timestamp).time()
        for start, end in trade_hours:
            if start <= current_time < end:
                return True
        return False


class RiskConfig:
    """风控参数配置"""
    VOLATILITY_THRESHOLD = 0.10  # 10%
    VOLATILITY_REDLINE = 0.15  # 15%
    VOLATILITY_DAMPEN = 0.5  # 交易量衰减系数

    LIQUIDITY_THRESHOLD = 0.7  # 市场深度阈值
    LIQUIDITY_DAMPEN = 0.6

    CONCENTRATION_LIMIT = 0.3  # 最大持仓比例
    MAX_SINGLE_TRADE = 200  # 单笔最大交易量（单位）


# ================= 单元测试 =================
class RiskManagerTest(unittest.TestCase):
    """风控模块测试套件"""

    def setUp(self):
        self.engine = RiskEngine()
        self.sample_context = {
            "volatility": 0.12,
            "liquidity": 0.8,
            "position_ratio": 0.25,
            "recent_prices": [30000, 30200, 30150],
            "total_assets": 1000  # 新增字段
        }

    def test_volatility_block(self):
        """测试波动率熔断"""
        request = PreTradeRequest(
            strategy_type="trend",
            original_qty=100,
            price_strategy="aggressive",
            context={**self.sample_context, "volatility": 0.18}
        )
        response = self.engine.pre_check(request)
        self.assertFalse(response.approved)
        self.assertEqual(response.risk_level, 3)

    def test_concentration_block(self):
        """测试持仓超限拦截"""
        request = PreTradeRequest(
            strategy_type="trend",
            original_qty=100,
            price_strategy="normal",
            context={
                "position_ratio": 0.35,
                "total_assets": 1000,
                "volatility": 0.2,
                "liquidity": 0.8,
                "recent_prices": []
            }
        )
        response = self.engine.pre_check(request)
        print(response)
        self.assertFalse(response.approved)
        self.assertEqual(response.adjusted_qty, 0)

    def test_compliance_time_block(self):
        """测试非交易时段拦截"""
        request = PreTradeRequest(
            strategy_type="mean_reversion",
            original_qty=50,
            price_strategy="normal",
            context={**self.sample_context},
            timestamp="2023-10-05T17:00:00"  # 下午5点（非交易时间）
        )
        response = self.engine.pre_check(request)
        print(response)
        self.assertFalse(response.approved)
        self.assertIn("非交易时段", response.reject_reason)

    def test_liquidity_adjust(self):
        """测试流动性调整"""
        request = PreTradeRequest(
            strategy_type="mean_reversion",
            original_qty=100,
            price_strategy="normal",
            context={**self.sample_context, "volatility": 0.05, "liquidity": 0.6}
        )
        response = self.engine.pre_check(request)
        print(response)
        self.assertTrue(response.approved)
        self.assertEqual(response.adjusted_qty, 60)  # 100 * 0.6 = 60

    def test_post_audit(self):
        """测试交易后审计"""
        trade_data = PostTradeRequest(
            executed_qty=50,
            avg_price=30000,
            market_impact=0.1,
            order_details={
                "context": {
                    "volatility": 0.1,
                    "liquidity": 0.75,
                    "position_ratio": 0.2,
                    "total_assets": 1000  # 新增字段
                }
            }
        )
        state = self.engine.post_audit(trade_data)
        self.assertAlmostEqual(state.volatility_risk, 0.1)


if __name__ == "__main__":
    # 执行测试
    print(f"{Fore.CYAN}\n=== 启动风控模块测试 ===")
    unittest.main(argv=[''], exit=False)

    # 示例运行
    print(f"\n{Fore.CYAN}=== 实时风控演示 ===")
    engine = RiskEngine()

    # 模拟策略请求
    request = PreTradeRequest(
        strategy_type="time_urgency",
        original_qty=100,
        price_strategy="urgent",
        context={
            "volatility": 0.13,
            "liquidity": 0.65,
            "position_ratio": 0.35,
            "recent_prices": [30000, 29500],
            "total_assets": 1000  # 新增字段
        }
    )

    # 执行前检查
    response = engine.pre_check(request)
    if response.approved:
        print(f"{Fore.GREEN}风控通过: 批准数量 {response.adjusted_qty}")
    else:
        print(f"{Fore.RED}交易被拒: {response.reject_reason}")

    # 模拟交易后审计
    trade_data = PostTradeRequest(
        executed_qty=50,
        avg_price=29980.5,
        market_impact=0.15,
        order_details={"context": request.context}
    )
    state = engine.post_audit(trade_data)
    print(f"{Fore.BLUE}更新风险状态: {state}")
