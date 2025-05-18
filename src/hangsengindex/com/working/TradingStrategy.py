import numpy as np

class TradingStrategy:
    """
    基于趋势的交易策略调整器

    参数：
    base_units - 基础交易量（默认10）
    max_units - 最大允许交易量（默认20）
    min_units - 最小允许交易量（默认2）
    upward_factor - 上涨趋势调整系数（默认0.2/点）
    downward_factor - 下跌趋势调整系数（默认0.3/点）
    """

    def __init__(self,
                 base_units=10,
                 max_units=20,
                 min_units=2,
                 upward_factor=0.2,
                 downward_factor=0.3):
        self.base = base_units
        self.max = max_units
        self.min = min_units
        self.upward_factor = upward_factor
        self.downward_factor = downward_factor

    def adjust_units(self, units: int, trend: str, slope: float) -> int:
        """
        根据趋势和斜率调整交易量

        参数：
        trend - 趋势类型（upward/downward/fluctuating）
        slope - 斜率值（点/秒）

        返回：调整后的交易量（整数）
        """
        if trend == "upward":
            adjusted = units * (1 - abs(slope) * self.upward_factor)
        elif trend == "downward":
            adjusted = units * (1 + abs(slope) * self.downward_factor)
        else:  # fluctuating
            return int(units)

        # 应用边界限制
        final_units = np.clip(adjusted, self.min, self.max)
        return int(round(final_units))

    def explain_adjustment(self, trend: str, slope: float) -> str:
        """生成调整说明"""
        units = self.adjust_units(trend, slope)
        explanation = {
            "upward": f"📈 上涨趋势斜率 {slope:.2f}点/秒 → 减少卖出量",
            "downward": f"📉 下跌趋势斜率 {slope:.2f}点/秒 → 增加卖出量",
            "fluctuating": f"📊 波动趋势 → 保持基础交易量"
        }[trend]
        return f"{explanation}（调整后：{units}手）"