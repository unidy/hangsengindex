# test_hsi_system.py
"""
HSI系统测试模块
功能：
1. 模拟实时HSI数据流
2. 调用趋势分析模块
3. 可视化展示结果
4. 控制台实时显示分析结果
"""

import numpy as np
import statsmodels.api as sm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from HSISlopeAnalyzer import HSISlopeAnalyzer

# 系统配置
DURATION = 300  # 测试时长（秒）
INITIAL_PRICE = 8368.2
TREND_THRESHOLD = 0.3

# 控制台颜色代码
COLOR = {
    "upward": "\033[92m",  # 绿色
    "downward": "\033[91m",  # 红色
    "fluctuating": "\033[93m",  # 黄色
    "reset": "\033[0m"
}


class HSISimulator:
    """HSI数据模拟生成器"""

    def __init__(self, mode='upward'):
        """
        参数：
        mode - 模拟模式：upward/downward/fluctuating
        """
        self.mode = mode
        self.current_time = datetime.now()
        self.timestep = 0

        # 不同模式的趋势参数
        self.trend_params = {
            'upward': {
                'base_trend': 0.6,  # 基础趋势系数
                'noise_scale': 2.5,  # 噪声幅度
                'cycle_func': lambda t: 5 * np.sin(t * 0.1)  # 周期函数
            },
            'downward': {
                'base_trend': -1.2,
                'noise_scale': 3.0,
                'cycle_func': lambda t: 3 * np.cos(t * 0.15)
            },
            'fluctuating': {
                'base_trend': 0.1,
                'noise_scale': 5.0,
                'cycle_func': lambda t: 4 * np.sin(t * 0.2)
            }
        }

    def generate_next(self):
        """生成下一时刻的HSI数据"""
        params = self.trend_params[self.mode]
        trend = params['base_trend'] * self.timestep
        noise = np.random.normal(0, params['noise_scale'])
        cycle = params['cycle_func'](self.timestep)

        price = INITIAL_PRICE + trend + noise + cycle
        timestamp = self.current_time + timedelta(seconds=self.timestep)
        self.timestep += 1
        return timestamp, round(price, 2)


class HSIVisualizer:
    """HSI可视化组件"""

    def __init__(self):
        self.fig, (self.ax_price, self.ax_slope) = plt.subplots(2, 1, figsize=(12, 8))

        # 价格趋势图设置
        self.price_line, = self.ax_price.plot([], [], label='HSI Price')
        self.regression_line, = self.ax_price.plot([], [], 'r--', label='Trend Line')
        self.ax_price.set_title('Real-time HSI Price Trend')
        self.ax_price.legend()
        self.ax_price.grid(True)

        # 斜率趋势图设置
        self.slope_line, = self.ax_slope.plot([], [], 'g-', label='Slope')
        self.ax_slope.set_title('Trend Slope Analysis')
        self.ax_slope.legend()
        self.ax_slope.grid(True)

    def update_plot(self, timestamps, prices, slopes, regression):
        """更新图表数据"""
        self.price_line.set_data(timestamps, prices)
        self.regression_line.set_data(timestamps, regression)
        self.slope_line.set_data(timestamps[1:], slopes)

        # 自动调整坐标轴
        for ax in [self.ax_price, self.ax_slope]:
            ax.relim()
            ax.autoscale_view()
        return self.price_line, self.regression_line, self.slope_line


def print_analysis(timestamp, price, trend, slope):
    """格式化输出分析结果"""
    color = COLOR.get(trend, COLOR['fluctuating'])
    trend_symbol = {
        "upward": "↑",
        "downward": "↓",
        "fluctuating": "~"
    }.get(trend, "")

    print(f"[{timestamp.strftime('%H:%M:%S')}] "
          f"Price: {price:8.2f} | "
          f"Trend: {color}{trend_symbol} {trend:11}{COLOR['reset']} | "
          f"Slope: {slope:6.2f}")


def run_test(mode='upward'):
    """运行测试系统"""
    # 初始化组件
    print(f"\n{' Starting HSI Trend Analysis System ':=^80}")
    print(f"|{'Simulation Mode':<20}: {mode:>58}|")
    print(f"|{'Initial Price':<20}: {INITIAL_PRICE:>58.2f}|")
    print(f"|{'Trend Threshold':<20}: ±{TREND_THRESHOLD:>56.1f}|")
    print(f"{'=' * 80}\n")

    simulator = HSISimulator(mode)
    analyzer = HSISlopeAnalyzer(TREND_THRESHOLD)
    visualizer = HSIVisualizer()

    # 数据存储
    timestamps = []
    prices = []
    slopes = []
    regressions = []

    def animate(frame):
        # 生成数据
        ts, price = simulator.generate_next()
        analyzer.add_data_point(ts, price)

        # 存储数据
        timestamps.append(ts)
        prices.append(price)

        # 计算趋势
        trend, slope = analyzer.calculate_slope()
        if trend:
            slopes.append(slope)
            # 为可视化重新计算回归线
            x = np.arange(len(prices))
            X = sm.add_constant(x)
            model = sm.OLS(prices, X).fit()
            regressions[:] = model.predict(X)

            # 控制台输出
            print_analysis(ts, price, trend, slope)

        # 更新图表
        return visualizer.update_plot(timestamps, prices, slopes, regressions)

    # 运行动画
    print("Starting real-time simulation...")
    print("Press Ctrl+C to stop early\n")
    ani = FuncAnimation(
        visualizer.fig,
        animate,
        frames=DURATION,
        interval=1000,
        blit=True
    )
    plt.show()


if __name__ == "__main__":
    try:
        run_test(mode='upward')
    except KeyboardInterrupt:
        print("\n\nSimulation stopped by user. Exiting...")