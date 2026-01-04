"""
Position manager for tracking and managing trading positions.
"""

from typing import List, Dict
from datetime import datetime
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import TradingOrder


class PositionManager:
    """
    Position manager for tracking trading history and performance.
    """
    
    def __init__(self, initial_position: int):
        """
        Initialize position manager.
        
        Args:
            initial_position: Starting position size
        """
        self.initial_position = initial_position
        self.current_position = initial_position
        self.executed_orders: List[TradingOrder] = []
        self.total_value = 0.0
        self.avg_execution_price = 0.0
    
    def record_execution(self, order: TradingOrder, execution_price: float):
        """
        Record order execution.
        
        Args:
            order: Executed TradingOrder
            execution_price: Actual execution price
        """
        self.executed_orders.append(order)
        
        # Update position
        if order.action == "SELL":
            self.current_position -= order.quantity
        elif order.action == "BUY":
            self.current_position += order.quantity
        
        # Update metrics
        trade_value = order.quantity * execution_price
        self.total_value += trade_value
        
        if len(self.executed_orders) > 0:
            total_qty = sum(o.quantity for o in self.executed_orders)
            self.avg_execution_price = self.total_value / total_qty if total_qty > 0 else 0.0
    
    def get_performance_metrics(self) -> Dict:
        """Get performance metrics."""
        sold_units = self.initial_position - self.current_position
        
        return {
            'initial_position': self.initial_position,
            'current_position': self.current_position,
            'sold_units': sold_units,
            'sold_percentage': sold_units / self.initial_position if self.initial_position > 0 else 0,
            'total_value': self.total_value,
            'avg_execution_price': self.avg_execution_price,
            'trade_count': len(self.executed_orders)
        }
    
    def get_trade_history(self) -> List[Dict]:
        """Get trade history summary."""
        history = []
        for order in self.executed_orders:
            history.append({
                'timestamp': order.timestamp,
                'strategy': order.strategy_type,
                'action': order.action,
                'quantity': order.quantity,
                'price': order.price,
                'rationale': order.rationale
            })
        return history
