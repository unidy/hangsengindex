from dataclasses import dataclass
from typing import List, Dict, Optional
from datetime import datetime


@dataclass
class MarketSignal:
    """统一市场信号数据模型"""
    # 核心交易信号
    direction: int  # 交易方向：1（看涨）/ -1（看跌）/ 0（中性）
    trend_strength: float  # 趋势强度：-1.0 ~ 1.0（下跌到上涨）
    volatility: float  # 波动率：0.0 ~ 1.0（低到高）
    time_pressure: float  # 时间压力：0.0 ~ 1.0（开盘到收盘压力递增）

    # 辅助分析指标
    strength: float = 0.0  # 信号强度：0.0 ~ 1.0（弱到强）
    confidence: float = 0.5  # 置信度：0.0 ~ 1.0（低到高）
    price: float = 0.0  # 当前参考价格

    # 异常与元数据
    anomalies: List[Dict] = None  # 异常检测结果（类型与严重度）
    metadata: Dict = None  # 扩展元数据（如基础评分、预测评分）
    timestamp: str = None  # ISO格式时间戳

    def __post_init__(self):
        """数据校验与默认值处理"""
        self.anomalies = self.anomalies or []
        self.metadata = self.metadata or {}
        self.timestamp = self.timestamp or datetime.now().isoformat()
