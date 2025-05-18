# 在原有系统中添加策略模块
from datetime import datetime

from HSISlopeAnalyzer import HSISlopeAnalyzer
from TradingStrategy import TradingStrategy


class HSITradingSystem:
    def __init__(self):
        self.analyzer = HSISlopeAnalyzer()
        self.strategy = TradingStrategy()

    def process_new_data(self, timestamp: datetime, price: float):
        """处理新数据点"""
        # 更新分析器
        self.analyzer.add_data_point(timestamp, price)

        # 获取趋势分析
        trend, slope = self.analyzer.calculate_slope()

        # 计算调整后的交易量
        if trend is None:  # 数据不足
            return 0
        units = self.strategy.adjust_units(trend, slope)

        # 生成交易信号（示例）
        print(self.strategy.explain_adjustment(trend, slope))
        return units