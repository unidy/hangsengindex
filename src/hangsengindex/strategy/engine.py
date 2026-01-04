"""
Strategy engine with priority-based strategy selection.
"""

import numpy as np
from typing import Dict, Optional
import logging
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import MarketSignal, TradingOrder
from hangsengindex.core.constants import StrategyTypes, PriceStrategies, OrderActions, Thresholds
from hangsengindex.config import StrategyConfig

logger = logging.getLogger(__name__)


class StrategyEngine:
    """
    Priority-based trading strategy engine.
    
    Implements 4 strategies with priority-based selection:
    1. Trend Following (highest priority when trend_strength > 0.7)
    2. Time Urgency (when time_pressure > 0.9)
    3. Mean Reversion (moderate volatility + weak trend)
    4. Default (fallback strategy)
    """
    
    def __init__(self, config: StrategyConfig = None):
        """
        Initialize strategy engine.
        
        Args:
            config: Strategy configuration
        """
        self.config = config or StrategyConfig()
        self.position = self.config.initial_units
        self.trade_history = []
    
    def generate_order(self, signal: MarketSignal) -> Optional[TradingOrder]:
        """
        Generate trading order from market signal.
        
        Args:
            signal: MarketSignal from analyzer
            
        Returns:
            TradingOrder or None if no trade
        """
        if self.position <= 0:
            logger.info("No remaining position, skipping order generation")
            return None
        
        try:
            # Identify strategy type (priority order)
            strategy_type = self._identify_strategy(signal)
            
            # Calculate base quantity
            base_qty = self._calculate_base_quantity(signal.time_pressure)
            
            # Apply strategy-specific adjustments
            adjusted_qty = self._apply_strategy_enhancement(base_qty, strategy_type, signal)
            
            # Apply risk adjustments
            final_qty = self._apply_risk_adjustment(adjusted_qty, strategy_type, signal)
            
            # Ensure minimum position reserve
            min_reserve = int(self.position * self.config.liquidity_ratio)
            final_qty = min(final_qty, self.position - min_reserve)
            final_qty = max(0, min(final_qty, self.config.max_single_order))
            
            if final_qty == 0:
                return None
            
            # Determine price strategy
            price_strategy = self._select_price_strategy(strategy_type, signal)
            
            # Generate order
            order = TradingOrder(
                strategy_type=strategy_type,
                action=OrderActions.SELL,  # Assuming sell-side strategy
                quantity=final_qty,
                price=signal.price,
                price_strategy=price_strategy,
                rationale=self._generate_rationale(strategy_type, signal, final_qty),
                metadata={
                    'original_qty': base_qty,
                    'adjusted_qty': adjusted_qty,
                    'signal_strength': signal.strength,
                    'signal_confidence': signal.confidence
                }
            )
            
            # Update position
            self.position -= final_qty
            self.trade_history.append(order)
            
            logger.info(f"Generated {strategy_type} order: {final_qty} units at {signal.price:.2f}")
            
            return order
            
        except Exception as e:
            logger.error(f"Order generation error: {e}")
            return None
    
    def _identify_strategy(self, signal: MarketSignal) -> str:
        """Identify strategy type based on signal (priority order)."""
        # Priority 1: Trend Following
        if abs(signal.trend_strength) > self.config.trend_strong_threshold:
            return StrategyTypes.TREND_FOLLOWING
        
        # Priority 2: Time Urgency
        if signal.time_pressure > self.config.time_urgent_threshold:
            return StrategyTypes.TIME_URGENCY
        
        # Priority 3: Mean Reversion
        vol_low, vol_high = self.config.mean_reversion_vol_range
        if (vol_low < signal.volatility < vol_high and 
            abs(signal.trend_strength) < 0.4):
            return StrategyTypes.MEAN_REVERSION
        
        # Default
        return StrategyTypes.DEFAULT
    
    def _calculate_base_quantity(self, time_pressure: float) -> int:
        """Calculate base order quantity with time decay."""
        base = self.position * self.config.base_sale_ratio
        decay = time_pressure ** (1 / self.config.time_decay_power)
        return max(1, int(base * decay))
    
    def _apply_strategy_enhancement(self, base_qty: int, strategy_type: str,
                                   signal: MarketSignal) -> int:
        """Apply strategy-specific enhancements."""
        if strategy_type == StrategyTypes.TREND_FOLLOWING:
            # Amplify for strong trends (at least 1.5x base)
            boost = 1 + self.config.trend_boost * signal.direction
            return max(int(base_qty * boost), int(base_qty * 1.5))
        
        elif strategy_type == StrategyTypes.TIME_URGENCY:
            # Sell 30% of remaining position
            return min(int(self.position * 0.3), self.position)
        
        elif strategy_type == StrategyTypes.MEAN_REVERSION:
            # Reduce quantity in mean reversion
            return int(base_qty * 0.8)
        
        else:  # DEFAULT
            return base_qty
    
    def _apply_risk_adjustment(self, qty: int, strategy_type: str,
                              signal: MarketSignal) -> int:
        """Apply risk-based quantity adjustments."""
        # Time urgency overrides volatility dampening
        if strategy_type == StrategyTypes.TIME_URGENCY:
            return qty
        
        # Volatility dampening
        if signal.volatility > Thresholds.VOLATILITY_HIGH:
            qty = int(qty * (1 - self.config.volatility_dampen))
        
        return qty
    
    def _select_price_strategy(self, strategy_type: str, signal: MarketSignal) -> str:
        """Select price execution strategy."""
        if strategy_type == StrategyTypes.TREND_FOLLOWING:
            return PriceStrategies.AGGRESSIVE if signal.volatility < 0.05 else PriceStrategies.OPTIMISTIC
        
        elif strategy_type == StrategyTypes.TIME_URGENCY:
            return PriceStrategies.URGENT
        
        elif strategy_type == StrategyTypes.MEAN_REVERSION:
            return PriceStrategies.NORMAL
        
        else:  # DEFAULT
            return PriceStrategies.CAUTIOUS if signal.volatility > 0.05 else PriceStrategies.NORMAL
    
    def _generate_rationale(self, strategy_type: str, signal: MarketSignal, qty: int) -> str:
        """Generate human-readable rationale."""
        rationales = {
            StrategyTypes.TREND_FOLLOWING: f"Strong trend detected (strength: {signal.trend_strength:.2f})",
            StrategyTypes.TIME_URGENCY: f"Time pressure high ({signal.time_pressure:.2%}), urgent liquidation",
            StrategyTypes.MEAN_REVERSION: f"Mean reversion opportunity (volatility: {signal.volatility:.2%})",
            StrategyTypes.DEFAULT: f"Standard gradual liquidation"
        }
        
        base_rationale = rationales.get(strategy_type, "Unknown strategy")
        return f"{base_rationale} | Selling {qty} units, {self.position} remaining"
    
    def get_position_status(self) -> Dict:
        """Get current position status."""
        return {
            'current_position': self.position,
            'initial_position': self.config.initial_units,
            'sold_units': self.config.initial_units - self.position,
            'sold_percentage': (self.config.initial_units - self.position) / self.config.initial_units,
            'trade_count': len(self.trade_history)
        }
