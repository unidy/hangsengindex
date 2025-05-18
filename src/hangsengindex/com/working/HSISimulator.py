import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import statsmodels.api as sm
from matplotlib.animation import FuncAnimation
from HSISlopeAnalyzer import HSISlopeAnalyzer

# 系统配置
DURATION = 300  # 测试时长（秒）
INITIAL_PRICE = 8368.2
TREND_THRESHOLD = 0.3


class HSISimulator:
    def __init__(self, mode='upward'):
        self.mode = mode
        self.trend_params = {
            'upward': {'base_trend': 0.6, 'noise_scale': 2.5},
            'downward': {'base_trend': -1.2, 'noise_scale': 3.0},
            'fluctuating': {'base_trend': 0.1, 'noise_scale': 5.0}
        }
        self.current_time = datetime.now()
        self.timestep = 0

    def generate_next(self):
        """生成下一时刻的HSI数据"""
        params = self.trend_params[self.mode]
        trend = params['base_trend'] * self.timestep
        noise = np.random.normal(0, params['noise_scale'])
        cycle = 5 * np.sin(self.timestep * 0.1) if self.mode != 'downward' else 3 * np.cos(self.timestep * 0.15)
        price = INITIAL_PRICE + trend + noise + cycle
        timestamp = self.current_time + timedelta(seconds=self.timestep)
        self.timestep += 1
        return timestamp, price


class HSIVisualizer:
    def __init__(self):
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        self.price_line, = self.ax1.plot([], [], label='Price')
        self.regression_line, = self.ax1.plot([], [], 'r--', label='Regression')
        self.slope_line, = self.ax2.plot([], [], 'g-', label='Slope')

        self.ax1.set_title('HSI Price Trend')
        self.ax1.legend()
        self.ax2.set_title('Slope Trend')
        self.ax2.legend()

    def update_plot(self, timestamps, prices, slopes, regression):
        """更新可视化图表"""
        self.price_line.set_data(timestamps, prices)
        self.regression_line.set_data(timestamps, regression)
        self.slope_line.set_data(timestamps[1:], slopes)

        for ax in [self.ax1, self.ax2]:
            ax.relim()
            ax.autoscale_view()
        return self.price_line, self.regression_line, self.slope_line


def run_test(mode='upward'):
    # 初始化组件
    simulator = HSISimulator(mode)
    analyzer = HSISlopeAnalyzer(TREND_THRESHOLD)
    visualizer = HSIVisualizer()

    # 存储数据的容器
    timestamps = []
    prices = []
    slopes = []
    regressions = []

    def animate(frame):
        # 生成新数据
        ts, price = simulator.generate_next()
        analyzer.add_data_point(ts, price)
        timestamps.append(ts)
        prices.append(price)

        # 计算趋势
        trend, slope = analyzer.calculate_slope()
        if trend is not None:
            slopes.append(slope)
            # 重新计算回归线用于可视化
            x = np.arange(len(prices))
            X = sm.add_constant(x)
            model = sm.OLS(prices, X).fit()
            regressions[:] = model.predict(X)

        # 更新图表
        return visualizer.update_plot(timestamps, prices, slopes, regressions)

    # 运行动画
    ani = FuncAnimation(visualizer.fig, animate, frames=DURATION, interval=1000, blit=True)
    plt.show()


if __name__ == "__main__":
    run_test(mode='upward')