"""
恒生指数分析模块 - 增强版
版本：2.3
功能特性：
1. 多因子融合分析（技术指标+市场情绪+波动率+时间压力）
2. 动态预测模型
3. 异常检测机制
4. 彩色控制台输出
5. 完整的类型注解和文档
"""

import numpy as np
from datetime import datetime, time, timedelta
from collections import deque
from typing import Dict, List, Deque, Optional
import unittest
import logging
from colorama import Fore, Style, init

from src.hangsengindex.com.MarketSignal import MarketSignal

# 初始化彩色输出和日志
init(autoreset=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HSAnalyzer")


# ================= 配置中心 =================
class AnalyzerConfig:
    """分析器全局配置"""

    MIN_PRICE_DATA = 5  # 最低需求价格数据点数

    # 数据配置
    PRICE_WINDOW = 390  # 6.5小时数据（每分钟）
    NEWS_WINDOW = 100  # 最新100条新闻

    # 信号权重
    TECH_WEIGHT = 0.35
    SENTIMENT_WEIGHT = 0.40
    VOLATILITY_WEIGHT = 0.15
    TIME_PRESSURE_WEIGHT = -0.10

    # 预测参数
    PREDICTION_WINDOWS = (5, 15, 60)  # 5分钟/15分钟/1小时

    # 异常阈值
    PRICE_GAP_THRESHOLD = 0.015  # 1.5%
    VOLATILITY_SPIKE_RATIO = 1.8


# ================= 核心分析引擎 =================
class EnhancedAnalyzer:
    """增强型市场分析引擎"""

    def __init__(self):
        """初始化分析引擎"""
        self.data = {
            'prices': np.array([], dtype=np.float64),
            'news': deque(maxlen=AnalyzerConfig.NEWS_WINDOW),
        }
        self.modules = self._initialize_submodules()
        self.last_update = datetime.now()

    def _initialize_submodules(self) -> Dict:
        """初始化子模块"""
        return {
            'tech': TechnicalAnalyzer(),
            'sentiment': NewsSentimentAnalyzer(),
            'volatility': VolatilityCalculator(),
            'anomaly': MarketAnomalyDetector(),
            'predictor': HybridPredictor()
        }

    def ingest_data(self, data: Dict) -> bool:
        """
        数据输入接口
        Args:
            data: 包含price和news的字典，格式：
                {'price': float, 'news': [{'content': str, 'timestamp': str}]}
        Returns:
            bool: 数据是否成功接收
        """
        try:
            # 处理价格数据
            if 'price' in data and isinstance(data['price'], (int, float)):
                price = float(data['price'])
                self.data['prices'] = np.append(
                    self.data['prices'][-AnalyzerConfig.PRICE_WINDOW + 1:],
                    price
                )

            # 处理新闻数据
            if 'news' in data and isinstance(data['news'], list):
                for item in data['news']:
                    if isinstance(item, dict) and 'content' in item:
                        self.data['news'].append({
                            'timestamp': item.get('timestamp', datetime.now().isoformat()),
                            'content': str(item['content'])[:200]
                        })
            return True
        except Exception as e:
            logger.error(f"数据输入错误: {str(e)}")
            return False

    def analyze(self) -> MarketSignal:
        """
        执行完整分析流程
        Returns:
            Dict: 包含方向(direction)、强度(strength)、置信度(confidence)等字段的信号字典
        """
        try:
            # 数据预处理
            features = self._preprocess_data()
            if features is None:
                return self._empty_signal()

            # 生成基础信号
            base_signals = self._generate_base_signals(features)

            # 生成预测信号
            predictions = self.modules['predictor'].predict(
                base_signals,
                features,
                sentiment_score=base_signals['sentiment']['score']
            )

            # 合成最终信号
            final_signal = self._synthesize_signal(base_signals, predictions, features)

            # 输出分析报告
            self._print_market_report(final_signal)

            """生成统一格式的市场信号"""
            return MarketSignal(
                direction=final_signal['direction'],
                trend_strength=final_signal['trend_strength'],
                volatility=final_signal['volatility'],
                time_pressure=final_signal['time_pressure'],
                strength=final_signal['strength'],
                confidence=final_signal['confidence'],
                price=final_signal['metadata']['price'],
                anomalies=final_signal['anomalies'],
                metadata={
                    'base_score': final_signal['metadata']['base_score'],
                    'pred_score': final_signal['metadata']['pred_score']
                }
            )
        except Exception as e:
            logger.error(f"分析流程异常: {str(e)}")
            return self._empty_signal()

    # ----------------- 私有方法 -----------------
    def _preprocess_data(self) -> Optional[Dict]:
        """数据预处理"""
        available_points = len(self.data['prices'])

        if len(self.data['prices']) < AnalyzerConfig.MIN_PRICE_DATA:
            logger.warning(
                f"价格数据不足（{available_points}/{AnalyzerConfig.MIN_PRICE_DATA}），"
                f"需要至少{AnalyzerConfig.MIN_PRICE_DATA}个数据点"
            )
            return None

        return {
            'prices': self.data['prices'],
            'news': list(self.data['news']),
            'time_factors': self._calculate_time_factors()
        }

    def _calculate_time_factors(self) -> Dict:
        """计算时间影响因子"""
        now = datetime.now()
        trading_duration = 0.0

        for session in [(time(9, 0), time(11, 30)), (time(13, 0), time(16, 0))]:
            start, end = session
            if start <= now.time() < end:
                session_start = datetime.combine(now.date(), start)
                trading_duration = (now - session_start).total_seconds() / 3600
                break

        return {
            'in_trading': trading_duration > 0,
            'time_pressure': min(1.0, trading_duration / 6.5)  # 6.5小时最大交易时长
        }

    def _generate_base_signals(self, features: Dict) -> Dict:
        """生成基础分析信号"""
        return {
            'tech': self.modules['tech'].analyze(features['prices']),
            'sentiment': self.modules['sentiment'].analyze(features['news']),
            'volatility': self.modules['volatility'].calculate(features['prices']),
            'anomalies': self.modules['anomaly'].detect(features)
        }

    def _synthesize_signal(self, base_signals: Dict, predictions: Dict, features: Dict) -> Dict:
        """合成最终交易信号"""
        # 基础评分
        base_score = (
                AnalyzerConfig.TECH_WEIGHT * base_signals['tech'].get('trend_strength', 0.0) +
                AnalyzerConfig.SENTIMENT_WEIGHT * base_signals['sentiment'].get('score', 0.0) +
                AnalyzerConfig.VOLATILITY_WEIGHT * base_signals['volatility'].get('current', 0.0) +
                AnalyzerConfig.TIME_PRESSURE_WEIGHT * features['time_factors'].get('time_pressure', 0.0)
        )

        # 预测评分
        pred_weights = np.array([0.5, 0.3, 0.2])
        pred_values = np.array([
            predictions.get('5min', 0.0),
            predictions.get('15min', 0.0),
            predictions.get('60min', 0.0)
        ])
        pred_score = np.dot(pred_weights, pred_values)

        # 综合评分
        final_score = 0.6 * base_score + 0.4 * pred_score

        # 异常覆盖机制
        if any(a['severity'] > 0.7 for a in base_signals['anomalies']):
            logger.warning("检测到严重市场异常，启用保守策略")
            final_score = -1.0

        return {
            'direction': 1 if final_score > 0 else -1,
            'strength': float(np.clip(abs(final_score), 0.0, 1.0)),
            'confidence': self._calculate_confidence(base_signals),
            'anomalies': base_signals['anomalies'],
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'base_score': base_score,
                'pred_score': pred_score,
                'price': self.data['prices'][-1] if len(self.data['prices']) > 0 else 0.0
            }
        }

    def _calculate_confidence(self, signals: Dict) -> float:
        """计算信号置信度"""
        tech_consistency = signals['tech'].get('trend_consistency', 0.0)
        vol_ratio = 1 - signals['volatility'].get('ratio', 1.0)
        data_completeness = len(self.data['prices']) / AnalyzerConfig.PRICE_WINDOW

        return float(np.clip(
            0.4 * tech_consistency +
            0.3 * vol_ratio +
            0.3 * data_completeness,
            0.0, 1.0
        ))

    def _print_market_report(self, signal: Dict):
        """打印市场分析报告"""
        available_points = len(self.data['prices'])

        print(f"\n{Fore.CYAN}=== 数据状态 ===")
        print(f"有效价格点数: {available_points}/{AnalyzerConfig.PRICE_WINDOW}")
        print(f"最新新闻条数: {len(self.data['news'])}")

        if available_points < AnalyzerConfig.MIN_PRICE_DATA:
            print(f"{Fore.RED}警告: 分析需要至少{AnalyzerConfig.MIN_PRICE_DATA}个价格数据点")

        color = Fore.GREEN if signal['direction'] == 1 else Fore.RED
        direction_str = "↑看涨" if signal['direction'] == 1 else "↓看跌"

        print(f"\n{Fore.CYAN}=== 市场分析报告 [{datetime.now().strftime('%H:%M:%S')}] ==={Style.RESET_ALL}")
        print(f"{color}方向: {direction_str}{Style.RESET_ALL}")
        print(f"强度: {signal['strength']:.2f}/1.0 | 置信度: {signal['confidence']:.2f}/1.0")
        print(f"当前价格: {signal['metadata']['price']:.2f}")

        if signal['anomalies']:
            print(f"\n{Fore.YELLOW}⚠️ 检测到{len(signal['anomalies'])}项异常:")
            for anomaly in signal['anomalies']:
                print(f"  - {anomaly['type']}: 严重度 {anomaly['severity']:.2f}")
            print(Style.RESET_ALL)

        print(f"\n{Fore.BLUE}详细评分:")
        print(f"基础评分: {signal['metadata']['base_score']:.2f}")
        print(f"预测评分: {signal['metadata']['pred_score']:.2f}{Style.RESET_ALL}")
        print("=" * 50)

    def _empty_signal(self) -> Dict:
        """生成空信号模板"""
        return {
            'direction': 0,
            'strength': 0.0,
            'confidence': 0.0,
            'anomalies': [],
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'base_score': 0.0,
                'pred_score': 0.0,
                'price': 0.0
            }
        }


# ================= 子模块实现 =================
class TechnicalAnalyzer:
    """技术指标分析器"""

    def analyze(self, prices: np.ndarray) -> Dict:
        if len(prices) < 15:
            return {}

        # 计算移动平均
        ## 移动平均线是常见的技术指标，用来平滑价格数据，观察趋势。所以这里用了简单移动平均（SMA）算法。
        ma5 = np.mean(prices[-5:])
        ma15 = np.mean(prices[-15:])

        # 趋势强度计算
        ## 用的是（ma5 - ma15）/ ma15，如果ma15不是零的话。这应该是在比较短期和中期均线的相对差异，可能类似于均线交叉策略中的信号。这个趋势强度可能反映短期趋势相对于中期趋势的强度，属于均线差值比率。
        trend_strength = (ma5 - ma15) / ma15 if ma15 != 0 else 0.0

        # 趋势一致性
        short_trend = np.polyfit(range(5), prices[-5:], 1)[0]
        mid_trend = np.polyfit(range(15), prices[-15:], 1)[0]
        trend_consistency = 1.0 if short_trend * mid_trend > 0 else 0.5

        return {
            'ma5': ma5,
            'ma15': ma15,
            'trend_strength': trend_strength,
            'trend_consistency': trend_consistency
        }


class NewsSentimentAnalyzer:
    """新闻情感分析器"""

    def __init__(self):
        self.keyword_weights = {
            'positive': {'暴涨': 0.9, '利好': 0.8, '突破': 0.7, '买入': 0.85},
            'negative': {'暴跌': -1.0, '利空': -0.9, '破位': -0.8, '卖出': -0.9, '战争': -1.0, '关税': -0.9,
                         'Trump': -0.8}
        }
        self.decay_rate = 0.95  # 每小时衰减率

    def analyze(self, news_items: List[Dict]) -> Dict:
        total_score = 0.0
        now = datetime.now()

        for item in news_items:
            try:
                # 计算时间衰减
                news_time = datetime.fromisoformat(item['timestamp'])
                hours_diff = (now - news_time).total_seconds() / 3600
                decay = self.decay_rate ** hours_diff

                # 关键词匹配
                content = item['content'].lower()
                for category in ['positive', 'negative']:
                    for kw, weight in self.keyword_weights[category].items():
                        if kw in content:
                            total_score += weight * decay
            except Exception as e:
                logger.warning(f"新闻处理异常: {str(e)}")
                continue

        return {'score': np.tanh(total_score / 3.0)}  # 使用tanh归一化


class VolatilityCalculator:
    """日内分钟级波动率计算器（优化版）"""

    def __init__(self):
        self.short_window = 5  # 短期窗口：5分钟
        self.long_window = 15  # 长期窗口：15分钟

    def calculate(self, prices: np.ndarray) -> Dict:
        # 数据长度至少需要覆盖长期窗口
        if len(prices) < self.long_window:
            return {'current': 0.0, 'ratio': 1.0}

        # 计算分钟级收益率
        returns = np.diff(prices) / prices[:-1]

        # 动态截取滚动窗口数据
        short_returns = returns[-self.short_window:]
        long_returns = returns[-self.long_window:]

        # 计算波动率（移除年化处理）
        short_term_vol = np.nanstd(short_returns)
        long_term_vol = np.nanstd(long_returns)

        # 计算波动率比率
        vol_ratio = short_term_vol / long_term_vol if long_term_vol != 0 else 1.0

        return {
            'current': short_term_vol,
            'ratio': vol_ratio
        }


# class VolatilityCalculator:
#     """波动率计算器"""
#
#     def calculate(self, prices: np.ndarray) -> Dict:
#         if len(prices) < 10:
#             return {'current': 0.0, 'ratio': 1.0}
#
#         returns = np.diff(prices) / prices[:-1]
#         short_term = np.nanstd(returns[-5:]) * np.sqrt(252)  # 年化波动率
#         long_term = np.nanstd(returns) * np.sqrt(252)
#
#         return {
#             'current': short_term,
#             'ratio': short_term / long_term if long_term != 0 else 1.0
#         }

class MarketAnomalyDetector:
    """市场异常检测器"""

    def detect(self, features: Dict) -> List[Dict]:
        anomalies = []
        prices = features.get('prices', np.array([]))
        volatility = features.get('volatility', {})

        # 价格跳空检测
        if len(prices) >= 2:
            price_gap = abs(prices[-1] - prices[-2]) / prices[-2]
            if price_gap > AnalyzerConfig.PRICE_GAP_THRESHOLD:
                anomalies.append({
                    'type': 'price_gap',
                    'severity': min(1.0, price_gap / (AnalyzerConfig.PRICE_GAP_THRESHOLD * 2))
                })

        # 波动率突变检测
        if volatility.get('ratio', 1.0) > AnalyzerConfig.VOLATILITY_SPIKE_RATIO:
            anomalies.append({
                'type': 'volatility_spike',
                'severity': 0.7 + min(0.3,
                                      (volatility['ratio'] - AnalyzerConfig.VOLATILITY_SPIKE_RATIO) / 0.5)
            })

        return anomalies


class HybridPredictor:
    """混合预测引擎"""

    def predict(self, base_signals: Dict, features: Dict, sentiment_score: float) -> Dict:
        prices = features.get('prices', np.array([]))
        min_data = max(5, AnalyzerConfig.MIN_PRICE_DATA)  # 动态最小值

        if len(prices) < min_data:
            logger.warning(f"预测数据不足（{len(prices)}/{min_data}），使用简化模型")
            return self._simple_prediction(prices)

        # 5分钟预测（技术+情绪）
        tech_strength = base_signals['tech'].get('trend_strength', 0.0)
        pred_5min = prices[-1] * (1 + 0.003 * tech_strength + 0.002 * sentiment_score)

        # 15分钟预测（加入波动率）
        volatility = base_signals['volatility'].get('current', 0.0)
        pred_15min = pred_5min * (1 + 0.0015 * tech_strength - 0.0003 * volatility)

        # 1小时预测（均值回归）
        if len(prices) > 60:
            hourly_base = np.mean(prices[-60:])
        else:
            hourly_base = prices[-1] if len(prices) > 0 else 0.0
        pred_60min = hourly_base * (1 + 0.001 * sentiment_score)

        return {
            '5min': max(pred_5min, 0.0),
            '15min': max(pred_15min, 0.0),
            '60min': max(pred_60min, 0.0)
        }

    def _simple_prediction(self, prices: np.ndarray) -> Dict:
        """简化预测模型"""
        last_price = prices[-1] if len(prices) > 0 else 0.0
        return {
            '5min': last_price,
            '15min': last_price,
            '60min': last_price
        }


# ================= 测试用例 =================
class AnalyzerTestSuite(unittest.TestCase):
    """分析器测试套件"""

    def setUp(self):
        self.analyzer = EnhancedAnalyzer()
        self.sample_news = [
            {'content': '恒生指数突破关键阻力位，多家机构上调评级', 'timestamp': datetime.now().isoformat()},
            {'content': '市场情绪乐观，交易量持续放大', 'timestamp': datetime.now().isoformat()}
        ]

    def test_low_data_scenario(self):
        """测试数据不足场景"""
        # 注入4个数据点（低于最低要求）
        for i in range(4):
            self.analyzer.ingest_data({'price': 30000 + i * 10})

        signal = self.analyzer.analyze()
        self.assertEqual(signal['direction'], 0)
        self.assertEqual(signal['strength'], 0.0)

    def test_gradual_data_accumulation(self):
        """测试数据逐步累积场景"""
        results = []
        for i in range(10):
            self.analyzer.ingest_data({'price': 30000 + i * 50})
            results.append(self.analyzer.analyze())

        # 验证前4次分析应无效
        for i in range(4):
            self.assertEqual(results[i]['direction'], 0)

        # 第5次开始有效分析
        self.assertNotEqual(results[4]['direction'], 0)

    def test_bull_market_scenario(self):
        """测试上涨行情场景"""
        # 注入上涨数据
        for i in range(100):
            price = 30000 + i * 50
            self.analyzer.ingest_data({'price': price})

        signal = self.analyzer.analyze()
        print("\n测试案例: 上涨行情")
        self.assertEqual(signal['direction'], 1)
        self.assertGreaterEqual(signal['strength'], 0.6)

    def test_news_impact_scenario(self):
        """测试新闻影响场景"""
        # 注入利好新闻
        for _ in range(10):
            self.analyzer.ingest_data({
                'price': 30000 + np.random.normal(0, 50),
                'news': self.sample_news
            })

        signal = self.analyzer.analyze()
        print("\n测试案例: 新闻影响")
        self.assertEqual(signal['direction'], 1)
        self.assertGreaterEqual(signal['strength'], 0.7)

    def test_anomaly_detection(self):
        """测试异常检测场景"""
        # 注入价格跳空
        for price in range(30000, 28000, -10):
            self.analyzer.ingest_data({'price': price})
        self.analyzer.ingest_data({'price': 265000})
        self.analyzer.ingest_data({'price': 24400})  #

        signal = self.analyzer.analyze()
        print(signal)
        print("\n测试案例: 价格跳空检测")
        self.assertTrue(any(a['type'] == 'price_gap' for a in signal['anomalies']))

    def test_edge_cases(self):
        """测试边界条件"""
        # 空数据测试
        empty_signal = self.analyzer.analyze()
        self.assertEqual(empty_signal['direction'], 0)

        # 单数据点测试
        self.analyzer.ingest_data({'price': 30000})
        single_signal = self.analyzer.analyze()
        self.assertEqual(single_signal['direction'], 0)


# ================= 主程序 =================
if __name__ == "__main__":
    # 执行单元测试
    print(f"{Fore.CYAN}\n=== 开始分析模块测试 ===")
    unittest.main(argv=[''], exit=False)

    # 实时演示
    print(f"\n{Fore.CYAN}=== 实时分析演示 ===")
    analyzer = EnhancedAnalyzer()

    # 模拟数据流
    demo_data = [
        {'price': 30000, 'news': [{'content': '市场平稳开盘'}]},
        {'price': 30200, 'news': [{'content': '技术指标显示上涨趋势'}]},
        {'price': 30500, 'news': [{'content': '机构资金大幅流入'}]},
        {'price': 30800, 'news': [{'content': '突破年内新高'}]},
        {'price': 31000, 'news': [{'content': '市场出现超买信号'}]},
    ]

    for price in range(31000, 28000, -10):
        demo_data.append({'price': price, 'news': [{'content': '市场平稳逐步下滑'}]})

    for data in demo_data:
        analyzer.ingest_data(data)
        print(f"\n{Fore.YELLOW}输入数据: 价格={data['price']} | 新闻='{data['news'][0]['content']}'{Style.RESET_ALL}")
        analyzer.analyze()
