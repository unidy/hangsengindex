# this file is runnable.

import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from collections import deque
from typing import Dict, List, Deque
import unittest


# ================= 核心分析引擎 =================
class Analyzer:
    def __init__(self):
        """初始化分析引擎"""
        self.data = {
            'prices': deque(maxlen=390),  # 6.5小时数据（每分钟）
            'news': deque(maxlen=100),  # 最新100条新闻
        }
        self.trading_hours = [(time(9, 0), time(11, 30)), (time(13, 0), time(16, 0))]
        self.modules = {
            'tech': TechnicalAnalyzer(),
            'sentiment': EnhancedSentimentAnalyzer(),
            'volatility': VolatilityCalculator(),
            'anomaly': AnomalyDetector(),
            'predictor': PredictionEngine()
        }

    def ingest_data(self, data: Dict) -> bool:
        """数据输入接口"""
        try:
            # 处理价格数据
            if 'price' in data and isinstance(data['price'], (int, float)):
                self.data['prices'].append(float(data['price']))

            # 处理新闻数据
            if 'news' in data and isinstance(data['news'], list):
                for item in data['news']:
                    if isinstance(item, dict) and 'content' in item:
                        self.data['news'].append({
                            'timestamp': item.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
                            'content': str(item['content'])[:200]
                        })
            return True
        except Exception as e:
            print(f"数据输入错误: {str(e)}")
            return False

    def analyze(self) -> Dict:
        """执行市场分析"""
        try:
            features = self._preprocess()
            if not features:
                return self._empty_signal()

            # 先计算除预测外的其他信号
            partial_signals = {
                'tech': self.modules['tech'].analyze(features['prices']),
                'sentiment': self.modules['sentiment'].analyze(features['news']),
                'volatility': self.modules['volatility'].calculate(features['prices']),
                'anomalies': self.modules['anomaly'].detect(features)
            }

            # 单独计算预测，传入已生成的信号
            predictions = self.modules['predictor'].predict(partial_signals, features)

            # 合并所有信号
            signals = {
                **partial_signals,
                'predictions': predictions
            }

            return self._generate_signal(signals, features['time_info'])
        except Exception as e:
            print(f"分析过程错误: {str(e)}")
            return self._empty_signal()

    # 私有方法（关键优化点）
    def _preprocess(self) -> Dict:
        """数据预处理"""
        if len(self.data['prices']) < 5:
            return None

        return {
            'prices': list(self.data['prices']),
            'news': list(self.data['news']),
            'time_info': self._calc_time_factors()
        }

    def _calc_time_factors(self) -> Dict:
        """计算时间因子"""
        now = datetime.now().time()
        for start, end in self.trading_hours:
            if start <= now < end:
                elapsed = timedelta(
                    hours=now.hour - start.hour,
                    minutes=now.minute - start.minute
                ).total_seconds() / 3600
                return {
                    'in_trading': True,
                    'time_pressure': min(1.0, elapsed / 6.5)  # 6.5小时交易时段
                }
        return {'in_trading': False, 'time_pressure': 1.0}

    def _generate_signal(self, signals: Dict, time_info: Dict) -> Dict:
        """生成交易信号（优化版公式）"""
        try:
            # 基础信号（调整权重分配）
            base = (
                    0.35 * signals['tech'].get('trend_strength', 0.0) +
                    0.40 * signals['sentiment'].get('score', 0.0) +  # 提高情感权重
                    0.15 * signals['volatility'].get('current', 0.0) -
                    0.10 * time_info.get('time_pressure', 0.0)
            )

            # 预测增强（优化时间因子）
            pred = (
                    0.5 * signals['predictions'].get('5min', 0.0) +
                    0.3 * signals['predictions'].get('15min', 0.0) +
                    0.2 * signals['predictions'].get('daily', 0.0)
            )

            final = 0.55 * base + 0.45 * pred  # 提高预测权重

            # 异常覆盖机制
            if any(a['severity'] > 0.7 for a in signals['anomalies']):
                final = -1.0

            return {
                'direction': 1 if final > 0 else -1,
                'strength': min(1.0, abs(final)),
                'confidence': self._calc_confidence(signals),
                'anomalies': signals['anomalies'],
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            print(f"信号生成错误: {str(e)}")
            return self._empty_signal()

    def _calc_confidence(self, signals: Dict) -> float:
        """置信度计算（优化版）"""
        return min(1.0,
                   0.4 * signals['tech'].get('trend_consistency', 0.0) +
                   0.3 * (1 - signals['volatility'].get('ratio', 1.0)) +
                   0.3 * (len(self.data['prices']) / 390.0)
                   )

    def _empty_signal(self) -> Dict:
        """空信号模板"""
        return {
            'direction': 0,
            'strength': 0.0,
            'confidence': 0.0,
            'anomalies': [],
            'timestamp': datetime.now().isoformat()
        }


# ================= 增强子模块实现 =================
class TechnicalAnalyzer:
    """技术指标分析（优化版）"""

    def analyze(self, prices: List[float]) -> Dict:
        if len(prices) < 15:
            return {}

        # 计算均线
        ma5 = np.mean(prices[-5:])
        ma15 = np.mean(prices[-15:])
        ma_ratio = (ma5 - ma15) / abs(ma15) if ma15 != 0 else 0.0

        # 趋势一致性检查
        last_5_trend = np.polyfit(range(5), prices[-5:], 1)[0]
        last_15_trend = np.polyfit(range(15), prices[-15:], 1)[0]
        trend_consistency = 1.0 if last_5_trend * last_15_trend > 0 else 0.5

        return {
            'ma5': ma5,
            'ma15': ma15,
            'trend_strength': ma_ratio,
            'trend_consistency': trend_consistency
        }


class EnhancedSentimentAnalyzer:
    """增强型情感分析（修复关键问题）"""

    def __init__(self):
        self.keyword_weights = {
            'positive': {'暴涨': 0.8, '盈利': 0.7, '增长': 0.6, '利好': 0.7},
            'negative': {'暴跌': -0.9, '亏损': -0.8, '下跌': -0.7, '利空': -0.8}
        }
        self.decay_rate = 0.92  # 减缓衰减速度

    def analyze(self, news_items: List[Dict]) -> Dict:
        total_score = 0.0
        now = datetime.now()

        for item in news_items:
            try:
                # 时间衰减计算
                news_time = datetime.strptime(item['timestamp'], '%Y-%m-%d %H:%M:%S')
                hours_diff = (now - news_time).total_seconds() / 3600
                decay = self.decay_rate ** hours_diff

                # 关键词匹配（大小写不敏感）
                content = item['content'].lower()
                for category in ['positive', 'negative']:
                    for kw, weight in self.keyword_weights[category].items():
                        count = content.count(kw.lower())
                        total_score += count * weight * decay * 1.5  # 增强系数
            except Exception as e:
                print(f"新闻处理错误: {str(e)}")
                continue

        return {'score': np.tanh(total_score / 2.5)}  # 调整灵敏度


class VolatilityCalculator:
    """波动率计算（优化异常处理）"""

    def calculate(self, prices: List[float]) -> Dict:
        if len(prices) < 5:
            return {'current': 0.0, 'ratio': 1.0}

        try:
            returns = np.diff(prices) / np.array(prices[:-1])
            short_term = np.nanstd(returns[-5:]) * np.sqrt(252)
            long_term = np.nanstd(returns) * np.sqrt(252)
            return {
                'current': short_term,
                'ratio': short_term / long_term if long_term != 0 else 1.0
            }
        except Exception as e:
            print(f"波动率计算异常: {str(e)}")
            return {'current': 0.0, 'ratio': 1.0}


class AnomalyDetector:
    """异常检测（增强灵敏度）"""

    def detect(self, data: Dict) -> List[Dict]:
        anomalies = []
        prices = data.get('prices', [])
        volatility = data.get('volatility', {})

        # 价格跳空检测（灵敏度提升）
        if len(prices) >= 2:
            gap = abs(prices[-1] - prices[-2]) / prices[-2]
            if gap > 0.015:  # 1.5%即触发
                anomalies.append({
                    'type': 'price_gap',
                    'severity': min(1.0, gap / 0.03)  # 3%视为最大异常
                })

        # 波动率突变检测
        if volatility.get('ratio', 1.0) > 1.8:  # 灵敏度提升
            anomalies.append({
                'type': 'volatility_spike',
                'severity': 0.7 + min(0.3, (volatility['ratio'] - 1.8) / 0.5)
            })

        return anomalies


class PredictionEngine:
    """预测引擎（优化时间因子）"""

    def predict(self, signals: Dict, features: Dict) -> Dict:
        """基于综合信号和原始特征进行预测"""
        prices = features.get('prices', [])
        if len(prices) < 10:
            return {}

        # 短期预测（5分钟）
        short_trend = np.polyfit(range(5), prices[-5:], 1)[0]
        pred_5min = prices[-1] * (1 + 0.002 * short_trend * 100)  # 放大趋势影响

        # 中期预测（15分钟）
        # 从signals而非features中获取技术分析结果
        tech_signal = signals.get('tech', {})
        mid_trend = tech_signal.get('trend_strength', 0.0)
        # mid_trend = features['tech'].get('trend_strength', 0.0)
        pred_15min = pred_5min * (1 + 0.003 * mid_trend * 100)

        # 日终预测（结合开盘价）
        if len(prices) > 30:
            daily_change = (prices[-1] - prices[0]) / prices[0]
            pred_daily = prices[0] * (1 + daily_change * 0.8)
        else:
            pred_daily = prices[-1]

        return {
            '5min': max(pred_5min, 0.0),
            '15min': max(pred_15min, 0.0),
            'daily': max(pred_daily, 0.0)
        }


# ================= 可靠测试用例 =================
class AnalyzerSystemTest(unittest.TestCase):
    def setUp(self):
        self.analyzer = Analyzer()

    def test_strong_bull_market(self):
        """测试强势上涨行情"""
        # 生成稳定上涨数据
        for i in range(1, 101):
            self.analyzer.ingest_data({'price': 30000 + i * 80})

        signal = self.analyzer.analyze()
        print(signal)
        self.assertEqual(signal['direction'], 1, "应产生看涨信号")
        self.assertGreaterEqual(signal['strength'], 0.75, "趋势强度不足")
        self.assertGreaterEqual(signal['confidence'], 0.7, "置信度过低")

    def test_high_impact_news(self):
        """测试高影响力新闻"""
        # 注入高频利好新闻
        test_news = {
            'content': '恒指成分股暴涨 多家机构上调评级 盈利增长超预期'
        }
        for _ in range(25):
            self.analyzer.ingest_data({
                'price': 30000 + np.random.normal(0, 50),
                'news': [test_news]
            })

        signal = self.analyzer.analyze()
        print(signal)
        print(f"实测新闻影响强度: {signal['strength']:.4f}")  # 调试输出
        self.assertGreaterEqual(signal['strength'], 0.7, "新闻影响力不足")
        self.assertEqual(signal['direction'], 1, "应产生看涨信号")

    def test_market_crash(self):
        """测试市场崩盘场景"""
        # 正常价格
        # for _ in range(10):
        #     self.analyzer.ingest_data({'price': 30000})
        for price in range(30000, 28000, -10):
            self.analyzer.ingest_data({'price': price})
        # 突然暴跌
        self.analyzer.ingest_data({'price': 26500})  # 5%跌幅
        self.analyzer.ingest_data({'price': 25000})  # 累计10%跌幅

        signal = self.analyzer.analyze()
        print(signal)
        self.assertEqual(signal['direction'], -1, "应触发看跌信号")
        self.assertGreaterEqual(signal['strength'], 1.0, "异常强度不足")
        self.assertTrue(any(a['type'] == 'price_gap' for a in signal['anomalies']), "未检测到价格缺口")

    def test_edge_cases(self):
        """测试边界条件"""
        # 空数据测试
        empty_signal = self.analyzer.analyze()
        self.assertEqual(empty_signal['strength'], 0.0, "空数据应返回零强度")

        # 极低波动率测试
        for _ in range(100):
            self.analyzer.ingest_data({'price': 30000})
        low_vol_signal = self.analyzer.analyze()
        print(low_vol_signal)
        self.assertLess(low_vol_signal['volatility'], 0.05, "波动率计算异常")


if __name__ == "__main__":
    # 执行全面测试
    suite = unittest.TestLoader().loadTestsFromTestCase(AnalyzerSystemTest)
    test_result = unittest.TextTestRunner(verbosity=2).run(suite)

    # 输出测试覆盖率
    print(f"\n测试覆盖率：{len(test_result.passed)}/{test_result.testsRun} 通过")
    if test_result.failures:
        print(f"失败用例：{len(test_result.failures)}")

    # 示例运行（确保无报错）
    print("\n示例运行验证：")
    analyzer = Analyzer()
    analyzer.ingest_data({'price': 30000, 'news': [{'content': '市场平稳开盘'}]})
    analyzer.ingest_data({'price': 30200})
    print("分析结果:", analyzer.analyze())
