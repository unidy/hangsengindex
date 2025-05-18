import pandas as pd
import numpy as np
import statsmodels.api as sm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt


def compute_cumulative_slope(df):
    """计算从起始时间到每个时间点的累积斜率"""
    df['slope'] = np.nan
    df['intercept'] = np.nan

    for i in range(1, len(df)):
        # 获取从开始到当前点的所有数据
        subset = df.iloc[:i + 1]
        x = np.arange(len(subset))  # 时间序列
        y = subset['current'].values

        # 执行线性回归
        X = sm.add_constant(x)
        model = sm.OLS(y, X).fit()

        # 存储斜率和截距
        df.at[i, 'slope'] = model.params[1]
        df.at[i, 'intercept'] = model.params[0]

    return df


def generate_test_data():
    """生成用户提供的测试数据"""
    data = {
        'time': ['9:00:00', '9:00:01', '9:00:02', '9:00:03', '9:00:04',
                 '9:00:05', '9:00:06', '9:00:07', '9:00:08', '9:00:09', '9:00:10'],
        'price': [28000, 28010, 28030, 28020, 28015,
                  28020, 28030, 28028, 28035, 28050, 28060]
    }
    df = pd.DataFrame(data)
    df['datetime'] = pd.to_datetime('2023-04-01 ' + df['time'])
    return df[['datetime', 'price']].rename(columns={'price': 'current'})


def visualize_results(df):
    """可视化结果"""
    plt.figure(figsize=(12, 6))

    # 原始价格曲线
    plt.subplot(2, 1, 1)
    plt.plot(df['datetime'], df['current'], label='Actual Price')
    plt.plot(df['datetime'], df['intercept'] + df['slope'] * np.arange(len(df)),
             'r--', label='Regression Line')
    plt.title('Price Trend with Regression Line')
    plt.legend()

    # 斜率变化
    plt.subplot(2, 1, 2)
    plt.plot(df['datetime'], df['slope'], 'g-', label='Cumulative Slope')
    plt.title('Slope Evolution')
    plt.legend()

    plt.tight_layout()
    plt.show()


# 执行测试
if __name__ == "__main__":
    # 生成测试数据
    test_df = generate_test_data()

    # 计算累积斜率
    result_df = compute_cumulative_slope(test_df)

    # 显示最终结果
    print("完整计算结果：")
    print(result_df[['datetime', 'current', 'slope']].tail(3))

    # 可视化展示
    visualize_results(result_df)

    # 理论值验证
    final_x = np.arange(len(result_df))
    final_y = result_df['current'].values
    theoretical_slope = np.polyfit(final_x, final_y, 1)[0]
    print(f"\n理论最终斜率：{theoretical_slope:.4f}")
    print(f"计算最终斜率：{result_df['slope'].iloc[-1]:.4f}")