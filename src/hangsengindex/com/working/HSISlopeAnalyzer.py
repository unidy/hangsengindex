# hsi_slope.py
"""
HSI趋势分析核心模块
功能：根据历史价格数据计算当前趋势和斜率
"""

import numpy as np
import statsmodels.api as sm
from datetime import datetime


class HSISlopeAnalyzer:
    """
    HSI趋势分析器

    参数：
    trend_threshold - 趋势判断阈值（默认0.3）
    """

    def __init__(self, trend_threshold=0.3):
        self.trend_threshold = trend_threshold
        self.timestamps = []  # 存储时间戳
        self.prices = []  # 存储对应价格

    def add_data_point(self, timestamp: datetime, price: float):
        """添加新的数据点"""
        self.timestamps.append(timestamp)
        self.prices.append(price)

    def calculate_slope(self):
        """
        计算当前趋势和斜率
        返回：(趋势类型, 斜率值)
        """
        if len(self.prices) < 2:
            return None, None  # 数据不足时返回空值

        # 使用普通最小二乘法进行线性回归
        x = np.arange(len(self.prices))
        X = sm.add_constant(x)  # 添加常数项

        model = sm.OLS(self.prices, X).fit()
        slope = model.params[1]  # 获取斜率参数

        # 根据阈值判断趋势类型
        if slope > self.trend_threshold:
            trend = "upward"
        elif slope < -self.trend_threshold:
            trend = "downward"
        else:
            trend = "fluctuating"

        return trend, round(slope, 4)