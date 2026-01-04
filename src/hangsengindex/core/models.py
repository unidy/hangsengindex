"""
Core data models for HSI Trading System.
Using dataclasses for type-safe, validated data structures.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class MarketData:
    """
    Market data for a single instrument at a point in time.
    
    Attributes:
        symbol: Instrument identifier (HSI, HSFI, VHSI, HSCAT100)
        timestamp: ISO format datetime string
        current: Current price
        high: Period high price (optional)
        low: Period low price (optional)
        turnover: Trading volume/turnover (optional)
    """
    symbol: str
    timestamp: str
    current: float
    high: Optional[float] = None
    low: Optional[float] = None
    turnover: Optional[float] = None
    
    def __post_init__(self):
        """Validate data after initialization."""
        if self.current <= 0:
            raise ValueError(f"Invalid current price: {self.current}")
        if self.high is not None and self.high < self.current:
            raise ValueError(f"High price {self.high} cannot be less than current {self.current}")
        if self.low is not None and self.low > self.current:
            raise ValueError(f"Low price {self.low} cannot be greater than current {self.current}")
        if self.turnover is not None and self.turnover < 0:
            raise ValueError(f"Turnover cannot be negative: {self.turnover}")


@dataclass
class MarketSignal:
    """
    Unified market signal from analysis engine.
    
    Attributes:
        direction: Trading direction (1=bullish, -1=bearish, 0=neutral)
        trend_strength: Trend magnitude (-1.0 to 1.0)
        volatility: Normalized volatility (0.0 to 1.0)
        time_pressure: Session progress (0.0 to 1.0)
        strength: Overall signal strength (0.0 to 1.0)
        confidence: Reliability score (0.0 to 1.0)
        price: Current reference price
        anomalies: List of detected anomalies
        metadata: Extensible key-value pairs
        timestamp: ISO format datetime
    """
    direction: int
    trend_strength: float
    volatility: float
    time_pressure: float
    strength: float = 0.0
    confidence: float = 0.5
    price: float = 0.0
    anomalies: List[Dict] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    timestamp: Optional[str] = None
    
    def __post_init__(self):
        """Validate and set defaults."""
        if self.direction not in (-1, 0, 1):
            raise ValueError(f"Direction must be -1, 0, or 1, got {self.direction}")
        if not -1.0 <= self.trend_strength <= 1.0:
            raise ValueError(f"Trend strength must be in [-1.0, 1.0], got {self.trend_strength}")
        if not 0.0 <= self.volatility <= 1.0:
            raise ValueError(f"Volatility must be in [0.0, 1.0], got {self.volatility}")
        if not 0.0 <= self.time_pressure <= 1.0:
            raise ValueError(f"Time pressure must be in [0.0, 1.0], got {self.time_pressure}")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"Strength must be in [0.0, 1.0], got {self.strength}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {self.confidence}")
        
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


@dataclass
class TradingOrder:
    """
    Trading order with strategy context.
    
    Attributes:
        strategy_type: Strategy identifier
        action: Order action (BUY, SELL, HOLD)
        quantity: Order size in units
        price: Target price or reference price
        price_strategy: Pricing approach
        timestamp: ISO format datetime
        rationale: Human-readable decision explanation
        metadata: Additional order context
    """
    strategy_type: str
    action: str
    quantity: int
    price: float
    price_strategy: str
    timestamp: Optional[str] = None
    rationale: str = ""
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate and set defaults."""
        if self.quantity < 0:
            raise ValueError(f"Quantity cannot be negative: {self.quantity}")
        if self.price < 0:
            raise ValueError(f"Price cannot be negative: {self.price}")
        if self.action not in ("BUY", "SELL", "HOLD"):
            raise ValueError(f"Invalid action: {self.action}")
        
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


@dataclass
class RiskAssessment:
    """
    Risk evaluation result from pre-trade checks.
    
    Attributes:
        approved: Whether trade is approved
        adjusted_qty: Modified quantity after risk adjustments
        reject_reason: Explanation if rejected
        risk_level: Severity score (0=none, 1=minor, 2=moderate, 3=critical)
        timestamp: ISO format datetime
    """
    approved: bool
    adjusted_qty: int
    reject_reason: Optional[str] = None
    risk_level: int = 0
    timestamp: Optional[str] = None
    
    def __post_init__(self):
        """Validate and set defaults."""
        if self.adjusted_qty < 0:
            raise ValueError(f"Adjusted quantity cannot be negative: {self.adjusted_qty}")
        if not 0 <= self.risk_level <= 3:
            raise ValueError(f"Risk level must be 0-3, got {self.risk_level}")
        if not self.approved and self.reject_reason is None:
            raise ValueError("Rejected orders must have a reject_reason")
        
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


@dataclass
class NewsItem:
    """
    News item for sentiment analysis.
    
    Attributes:
        content: News content text
        timestamp: ISO format datetime string
        source: News source identifier (optional)
    """
    content: str
    timestamp: str
    source: Optional[str] = None
    
    def __post_init__(self):
        """Validate content."""
        if not self.content or len(self.content.strip()) == 0:
            raise ValueError("News content cannot be empty")


@dataclass  
class AnomalyEvent:
    """
    Detected market anomaly.
    
    Attributes:
        anomaly_type: Type of anomaly (price_gap, volatility_spike, etc.)
        severity: Severity score (0.0 to 1.0)
        description: Human-readable description
        timestamp: ISO format datetime
        metadata: Additional anomaly context
    """
    anomaly_type: str
    severity: float
    description: str
    timestamp: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate and set defaults."""
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError(f"Severity must be in [0.0, 1.0], got {self.severity}")
        
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for legacy compatibility."""
        return {
            'type': self.anomaly_type,
            'severity': self.severity,
            'description': self.description,
            'timestamp': self.timestamp,
            **self.metadata
        }
