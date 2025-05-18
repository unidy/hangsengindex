import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime, timedelta

# 系统配置参数
DURATION = 300  # 运行时长（秒）
INITIAL_PRICE = 28000  # 初始价格


class RealTimeHSISimulator:
    def __init__(self, mode='upward'):
        self.mode = mode
        self.start_time = datetime.now()
        self.current_time = self.start_time
        self.data = []
        self.slopes = []
        self.fig, self.axs = plt.subplots(2, 1, figsize=(12, 8))

        # 初始化图表
        self.axs[0].set_title('HSI Price Trend')
        self.axs[0].set_ylabel('Price')
        self.price_line, = self.axs[0].plot([], [], label='Actual Price')
        self.regression_line, = self.axs[0].plot([], [], 'r--', label='Regression Line')
        self.axs[0].legend()

        self.axs[1].set_title('Trend Slope')
        self.axs[1].set_ylabel('Slope')
        self.slope_line, = self.axs[1].plot([], [], 'g-')

        # 趋势参数配置
        self.trend_params = {
            'upward': {'base_trend': 0.8, 'noise_scale': 2.5},
            'downward': {'base_trend': -1.2, 'noise_scale': 3.0},
            'fluctuating': {'base_trend': 0.1, 'noise_scale': 5.0}
        }

    def _generate_price(self, t):
        """生成模拟价格"""
        params = self.trend_params[self.mode]
        trend = params['base_trend'] * t
        noise = np.random.normal(0, params['noise_scale'])

        # 添加周期性波动
        cycle = 5 * np.sin(t * 0.1) if self.mode != 'downward' else 3 * np.cos(t * 0.15)

        return INITIAL_PRICE + trend + noise + cycle

    def _compute_regression(self):
        """计算累积回归模型"""
        x = np.arange(len(self.data))
        y = [d[1] for d in self.data]
        X = sm.add_constant(x)
        return sm.OLS(y, X).fit()  # 返回完整模型

    def _update_plot(self, frame):
        """动态更新图表"""
        # 生成新数据点
        elapsed = (datetime.now() - self.start_time).seconds
        if elapsed >= DURATION:
            plt.close()
            return

        t = len(self.data)
        price = self._generate_price(t)
        self.current_time += timedelta(seconds=1)
        self.data.append((self.current_time, price))

        # 计算回归模型
        if t >= 1:
            model = self._compute_regression()  # 获取完整模型
            self.slopes.append(model.params[1])  # 存储斜率

        # 更新价格图表
        times = [d[0] for d in self.data]
        prices = [d[1] for d in self.data]
        self.price_line.set_data(times, prices)

        # 更新回归线（仅当有足够数据时）
        if t >= 1:
            x = np.arange(len(self.data))
            regression = model.params[0] + model.params[1] * x  # 使用模型参数
            self.regression_line.set_data(times, regression)

        # 更新斜率图表
        if len(self.slopes) > 0:
            slope_times = [d[0] for d in self.data[1:]]  # 斜率从第二个点开始
            self.slope_line.set_data(slope_times, self.slopes)

        # 调整坐标轴范围
        for ax in self.axs:
            ax.relim()
            ax.autoscale_view()

        return self.price_line, self.regression_line, self.slope_line

    def run(self):
        """启动模拟"""
        ani = FuncAnimation(self.fig, self._update_plot, interval=1000)
        plt.show()


# 运行测试案例（修复后）
def run_simulation(mode='upward'):
    print(f"Starting {mode} trend simulation...")
    simulator = RealTimeHSISimulator(mode)
    simulator.run()


if __name__ == "__main__":
    run_simulation('upward')  # 测试波动上升趋势