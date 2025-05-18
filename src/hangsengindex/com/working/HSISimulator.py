# test_hsi_system.py
"""
完整测试系统
包含：数据模拟、趋势分析、策略调整、可视化展示
"""

import numpy as np
import statsmodels.api as sm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from HSISlopeAnalyzer import HSISlopeAnalyzer
from TradingStrategy import TradingStrategy

# 系统配置
DURATION = 600  # 测试时长（秒）
INITIAL_PRICE = 28000
TREND_THRESHOLD = 0.5

# ANSI颜色代码
COLOR = {
    "upward": "\033[92m",
    "downward": "\033[91m",
    "fluctuating": "\033[93m",
    "reset": "\033[0m"
}


class HSISimulator:
    """HSI数据模拟器"""

    def __init__(self, mode="upward"):
        # 初始化模拟参数
        self.mode = mode
        self.current_time = datetime.now()
        self.params = {
            "upward": {"base": 0.8, "noise": 5, "cycle": lambda t: 10 * np.sin(t / 10)},
            "downward": {"base": -1.2, "noise": 7, "cycle": lambda t: 8 * np.cos(t / 8)},
            "fluctuating": {"base": 0.1, "noise": 10, "cycle": lambda t: 15 * np.sin(t / 12)}
        }
        self.timestep = 0

    def generate(self):
        """生成下一时刻数据"""
        p = self.params[self.mode]
        price = INITIAL_PRICE + \
                p["base"] * self.timestep + \
                np.random.normal(0, p["noise"]) + \
                p["cycle"](self.timestep)
        self.timestep += 1
        return self.current_time + timedelta(seconds=self.timestep), round(price, 2)


class HSIVisualizer:
    """实时可视化组件"""

    def __init__(self):
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(14, 8))
        # 价格图表设置
        self.price_line, = self.ax1.plot([], [], lw=1.5, label='HSI Price')
        self.trend_line, = self.ax1.plot([], [], 'r--', lw=1.2, label='Trend Line')
        self.ax1.set_title('Real-time HSI Trend Analysis')
        self.ax1.legend()
        self.ax1.grid(True)

        # 交易量图表设置
        self.units_line, = self.ax2.plot([], [], 'g-', lw=1.5, label='Trading Units')
        self.ax2.set_title('Trading Strategy Adjustment')
        self.ax2.set_ylim(0, 25)
        self.ax2.legend()
        self.ax2.grid(True)

    def update(self, timestamps, prices, units, trend_data):
        """更新图表数据"""
        # 更新价格图表
        self.price_line.set_data(timestamps, prices)
        self.trend_line.set_data(timestamps, trend_data)

        # 更新交易量图表
        self.units_line.set_data(timestamps[1:], units)

        # 自动调整坐标轴
        for ax in [self.ax1, self.ax2]:
            ax.relim()
            ax.autoscale_view()
        return self.price_line, self.trend_line, self.units_line


def print_header(mode):
    """打印系统启动信息"""
    print("\n" + "=" * 60)
    print(f" HSI Trading System - {mode.capitalize()} Trend Mode ")
    print("=" * 60)
    print(f"Initial Price: {INITIAL_PRICE}")
    print(f"Trend Threshold: ±{TREND_THRESHOLD}")
    print(f"Simulation Duration: {DURATION // 60} minutes")
    print("=" * 60 + "\n")


def run_full_system(mode="upward"):
    """运行完整交易系统"""
    # 初始化组件
    print_header(mode)
    simulator = HSISimulator(mode)
    analyzer = HSISlopeAnalyzer(TREND_THRESHOLD)
    strategy = TradingStrategy()
    visualizer = HSIVisualizer()

    # 数据存储
    timestamps = []
    prices = []
    units = []
    trends = []

    def animate(frame):
        # 生成新数据
        ts, price = simulator.generate()
        analyzer.add_data_point(ts, price)

        # 存储基础数据
        timestamps.append(ts)
        prices.append(price)
        total_units = 100
        start_units = 10
        remaining_units = 100

        # 计算趋势
        trend, slope = analyzer.calculate_slope()
        if trend:
            # 计算调整后的交易量
            unit = strategy.adjust_units(start_units, trend, slope)
            units.append(unit)

            # 计算回归线数据用于显示
            x = np.arange(len(prices))
            X = sm.add_constant(x)
            model = sm.OLS(prices, X).fit()
            trends.append(model.predict(X))

            # 控制台输出
            color = COLOR.get(trend, "")
            print(f"{color}[{ts.strftime('%H:%M:%S')}] Price: {price} | "
                  f"Trend: {trend} | "
                  f"Slope: {slope:.2f} | Units: {start_units} -> {unit}{COLOR['reset']}")

            remaining_units = remaining_units - unit
            start_units = min(10, remaining_units)
        # 更新图表
        return visualizer.update(timestamps, prices, units, trends[-1] if trends else [])

    # 启动动画
    ani = FuncAnimation(visualizer.fig, animate, frames=DURATION, interval=1000, blit=True)
    plt.show()


if __name__ == "__main__":
    try:
        run_full_system(mode="upward")  # 可更改为 downward 或 fluctuating
    except KeyboardInterrupt:
        print("\nSystem shutdown requested. Exiting safely...")