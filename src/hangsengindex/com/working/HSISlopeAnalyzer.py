import numpy as np
import statsmodels.api as sm
from datetime import datetime


class HSISlopeAnalyzer:
    def __init__(self, trend_threshold=0.3):
        self.trend_threshold = trend_threshold
        self.timestamps = []
        self.prices = []

    def add_data_point(self, timestamp: datetime, price: float):
        """添加新的HSI数据点"""
        self.timestamps.append(timestamp)
        self.prices.append(price)

    def calculate_slope(self):
        """计算当前趋势和斜率"""
        if len(self.prices) < 2:
            return None, None

        x = np.arange(len(self.prices))
        X = sm.add_constant(x)
        model = sm.OLS(self.prices, X).fit()
        slope = model.params[1]

        if slope > self.trend_threshold:
            trend = "upward"
        elif slope < -self.trend_threshold:
            trend = "downward"
        else:
            trend = "fluctuating"

        return trend, slope