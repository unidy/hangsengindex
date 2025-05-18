import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime, timedelta
from enum import Enum


class TrendType(Enum):
    UPWARD = 1
    DOWNWARD = 2
    FLUCTUATING = 3


class HSIAnalyzer:
    def __init__(self, initial_units=10):
        self.data = pd.DataFrame(columns=['datetime', 'current'])
        self.slopes = []
        self.trends = []
        self.fig, self.axs = plt.subplots(3, 1, figsize=(15, 10))
        self.initial_units = initial_units

        # 初始化图表
        self._init_plots()
        self.regression_line = None
        self.slope_threshold = 0.5  # 趋势判断阈值（点/秒）
        self.window_size = 30  # 趋势稳定窗口（秒）

    def _init_plots(self):
        """初始化可视化图表"""
        titles = ['HSI Price Trend', 'Real-time Slope', 'Trading Signal']
        ylabels = ['Price', 'Slope (points/sec)', 'Units']

        for ax, title, ylabel in zip(self.axs, titles, ylabels):
            ax.clear()
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.grid(True)

        self.price_line, = self.axs[0].plot([], [], label='Actual Price')
        self.regression_line, = self.axs[0].plot([], [], 'r--', label='Trend Line')
        self.slope_line, = self.axs[1].plot([], [], 'g-', label='Slope')
        self.signal_line, = self.axs[2].plot([], [], 'b-', label='Trading Units')
        self.axs[0].legend()

    def _preprocess_data(self, new_data):
        """数据预处理"""
        # 合并日期时间
        new_data['datetime'] = pd.to_datetime(
            new_data['date'] + ' ' + new_data['time'],
            format='%d/%m/%Y %H:%M:%S'
        )

        # 过滤有效交易数据
        valid_data = new_data[new_data['status'] == 'T']
        return valid_data[['datetime', 'current']]

    def _compute_regression(self):
        """计算累积回归"""
        if len(self.data) < 2:
            return None

        x = np.arange(len(self.data))
        y = self.data['current'].values
        X = sm.add__const(x)
        model = sm.OLS(y, X).fit()
        return model

    def _determine_trend(self, current_slope):
        """判断趋势类型"""
        if len(self.slopes) < self.window_size:
            return TrendType.FLUCTUATING

        # 计算窗口内斜率稳定性
        recent_slopes = self.slopes[-self.window_size:]
        slope_std = np.std(recent_slopes)

        if slope_std > self.slope_threshold / 2:
            return TrendType.FLUCTUATING

        avg_slope = np.mean(recent_slopes)
        if avg_slope > self.slope_threshold:
            return TrendType.UPWARD
        elif avg_slope < -self.slope_threshold:
            return TrendType.DOWNWARD
        else:
            return TrendType.FLUCTUATING

    def process_data(self, new_data):
        """处理新数据"""
        # 预处理
        processed = self._preprocess_data(new_data)
        self.data = pd.concat([self.data, processed]).sort_values('datetime')

        # 计算回归
        model = self._compute_regression()
        if model:
            current_slope = model.params[1]
            self.slopes.append(current_slope)
            current_trend = self._determine_trend(current_slope)
            self.trends.append(current_trend)

            return {
                'trend': current_trend,
                'slope': current_slope,
                'units': self._calculate_units(current_trend, current_slope)
            }
        return None

    def _calculate_units(self, trend, slope):
        """计算交易量"""
        base_units = self.initial_units

        if trend == TrendType.UPWARD:
            return max(base_units * (1 - abs(slope) * 0.5), 0.2 * base_units)
        elif trend == TrendType.DOWNWARD:
            return min(base_units * (1 + abs(slope) * 0.8), 3.0 * base_units)
        else:
            return base_units

    def _update_plot(self, frame):
        """实时更新图表"""
        if len(self.data) == 0:
            return

        # 更新价格趋势
        self.price_line.set_data(self.data['datetime'], self.data['current'])

        # 更新回归线
        model = self._compute_regression()
        if model:
            regression = model.predict(sm.add_constant(np.arange(len(self.data))))
            self.regression_line.set_data(self.data['datetime'], regression)

        # 更新斜率
        if len(self.slopes) > 0:
            self.slope_line.set_data(self.data['datetime'][1:], self.slopes)

        # 更新交易信号
        if len(self.trends) > 0:
            units = [self._calculate_units(t, s) for t, s in zip(self.trends, self.slopes)]
            self.signal_line.set_data(self.data['datetime'][1:], units)

        # 自动缩放坐标轴
        for ax in self.axs:
            ax.relim()
            ax.autoscale_view()

        return self.price_line, self.regression_line, self.slope_line, self.signal_line

    def start_realtime(self):
        """启动实时模式"""
        ani = FuncAnimation(self.fig, self._update_plot, interval=2000)
        plt.show()


# 测试用例
class DataGenerator:
    @staticmethod
    def generate_case(case_type, duration=300):
        base_time = datetime(2023, 4, 1, 15, 0, 0)
        data = []

        for i in range(duration):
            record = {
                'date': base_time.strftime('%d/%m/%Y'),
                'time': (base_time + timedelta(seconds=i)).strftime('%H:%M:%S'),
                'status': 'T',
                'current': DataGenerator._generate_price(case_type, i),
                'turnover': np.random.randint(9e10, 1e11),
                'high': 0,
                'low': 0,
                'change': np.random.uniform(-50, 50),
                'percent': np.random.uniform(-1.0, 1.0)
            }
            data.append(record)

        df = pd.DataFrame(data)
        df['high'] = df['current'].cummax()
        df['low'] = df['current'].cummin()
        return df

    @staticmethod
    def _generate_price(case_type, t):
        if case_type == 'upward':
            return 28000 + 0.8 * t + 5 * np.sin(t * 0.1) + np.random.normal(0, 2)
        elif case_type == 'downward':
            return 28500 - 1.2 * t + 3 * np.cos(t * 0.2) + np.random.normal(0, 3)
        else:
            return 28000 + 0.1 * t + 5 * np.random.normal(0, 1)


# 运行测试
if __name__ == "__main__":
    # 生成测试数据
    test_data = DataGenerator.generate_case('upward', 300)

    # 初始化分析器
    analyzer = HSIAnalyzer()


    # 模拟实时输入
    def simulate_realtime():
        for idx in range(0, len(test_data), 2):  # 每2秒输入一次
            yield test_data.iloc[idx:idx + 1]


    gen = simulate_realtime()

    # 启动可视化
    analyzer.start_realtime()

    # 处理数据
    for chunk in gen:
        result = analyzer.process_data(chunk)
        if result:
            print(f"[{chunk['datetime'].iloc[0]}] Trend: {result['trend'].name}")
            print(f"Slope: {result['slope']:.2f}  Units: {result['units']:.1f}")