# Hang Seng Index Trading System - Rewrite Specification

## Executive Summary

This document provides a comprehensive specification for rewriting the existing Hang Seng Index (HSI) trading system. The current codebase contains multiple iterations and experimental versions scattered across different directories, implementing various trading strategies, market analysis, and risk management components. This specification consolidates the domain knowledge, architectural patterns, and functional requirements to guide a clean, maintainable rewrite.

## Project Overview

### Business Context

The system is designed to automate trading decisions for Hang Seng Index-related instruments through:
- Real-time market data analysis and price prediction
- Multi-strategy trading decision engine
- Risk management and compliance controls
- Position management and order execution simulation

### Current System Analysis

The existing codebase reveals several implementation approaches:

**Directory Structure Analysis:**
- `src/hangsengindex/com/working/` - Latest working implementations
- `src/hangsengindex/com/v2/` through `src/hangsengindex/com/v5/` - Historical iterations
- `src/hangsengindex/com/analyzer-backup/` - Backup versions
- `src/codecup.py` - Advanced ML-based implementation with LSTM and Prophet

**Key Observations:**
- Multiple parallel implementations with overlapping functionality
- Evolution from simple slope-based strategies to complex multi-factor models
- Inconsistent data models and interfaces between components
- Mix of simple statistical models and advanced ML approaches
- Scattered configuration and hardcoded parameters

## Functional Requirements

### Core Capabilities

#### 1. Market Data Processing

**Data Sources:**
- HSI (Hang Seng Index) - 2-second frequency
- HSFI (HSI Futures) - 15-second frequency
- VHSI (Volatility Index) - 15-second frequency
- HSCAT100 (Category Index) - 2-second frequency

**Processing Requirements:**
- Multi-frequency data alignment and resampling
- Missing data interpolation using appropriate methods (cubic spline, forward fill)
- Holiday and non-trading hour filtering
- Rolling window management for historical context
- Real-time data ingestion with configurable buffer sizes

**Data Quality Checks:**
- Price gap detection beyond threshold (default: 1.5%)
- Volatility spike identification
- Data completeness validation
- Timestamp consistency verification

#### 2. Feature Engineering

**Technical Indicators:**
- Moving Averages (MA5, MA15 or configurable periods)
- RSI (Relative Strength Index) with configurable window
- MACD (Moving Average Convergence Divergence)
- Price momentum and rate of change
- Volume ratio against historical averages

**Market Microstructure Features:**
- Futures premium/discount calculation
- Bid-ask spread analysis
- Order book depth metrics (when available)
- Market impact estimation

**Volatility Metrics:**
- Intraday volatility (short-term: 5-minute, long-term: 15-minute windows)
- Volatility ratio (short/long-term)
- Z-score normalization against historical volatility
- VHSI integration as external volatility indicator

**Cross-Market Features:**
- HSI-HSCAT100 correlation (rolling 30-period)
- Futures basis and term structure
- Cross-asset momentum divergence

**Time-Based Features:**
- Trading session progress (0.0 to 1.0)
- Time pressure calculation based on position liquidation deadline
- Intraday seasonal patterns
- Trading hours validation (morning: 09:30-11:30, afternoon: 13:00-16:00)

#### 3. Market Analysis Engine

**Trend Detection:**
- Linear regression-based slope calculation
- Trend classification: upward, downward, fluctuating
- Trend strength quantification (-1.0 to 1.0 scale)
- Trend consistency measurement across multiple timeframes
- Configurable trend threshold (default: 0.3 points/second)

**Sentiment Analysis:**
- News keyword extraction and weighting
- Sentiment scoring with temporal decay
- Keyword categories:
  - Positive: 暴涨 (0.9), 利好 (0.8), 突破 (0.7), 买入 (0.85)
  - Negative: 暴跌 (-1.0), 利空 (-0.9), 破位 (-0.8), 卖出 (-0.9), 战争 (-1.0), 关税 (-0.9), Trump (-0.8)
- Time-based sentiment decay (default: 0.95 per hour)
- Aggregation using hyperbolic tangent normalization

**Anomaly Detection:**
- Price jump detection with configurable threshold
- Volatility spike identification
- Liquidity drought warnings
- Volume anomaly detection
- Severity scoring (0.0 to 1.0)

**Predictive Models:**

Multi-horizon prediction framework:
- Short-term (5-minute): Technical indicators + sentiment
- Medium-term (15-minute): Technical + volatility adjustment
- Long-term (60-minute): Mean reversion with sentiment

Prediction approaches (system should support multiple):
- Linear regression with standardized features
- LSTM-based time series prediction (optional advanced feature)
- Prophet for seasonal pattern correction (optional advanced feature)
- Hybrid ensemble combining multiple models

#### 4. Trading Strategy Engine

**Strategy Types:**

The system implements a priority-based strategy selection:

1. **Trend Following Strategy**
   - Activation condition: Trend strength > 0.7
   - Position adjustment: Base quantity × (1 + 0.4 × direction)
   - Minimum boost: 1.5× base quantity
   - Price strategy: Aggressive (low volatility) or Optimistic (normal volatility)

2. **Time Urgency Strategy**
   - Activation condition: Time pressure > 0.9
   - Position adjustment: Sell 30% of remaining position
   - Price strategy: Urgent execution
   - Overrides volatility dampening

3. **Mean Reversion Strategy**
   - Activation condition: Volatility in range [0.3, 0.5] AND trend strength < 0.4
   - Position adjustment: 80% of base quantity
   - Price strategy: Normal pricing

4. **Default Strategy**
   - Fallback when no specific conditions met
   - Position adjustment: Base quantity (20% of position)
   - Price strategy: Cautious (high volatility) or Normal (otherwise)

**Order Generation:**

Base quantity calculation:
- Formula: Position × Base Sale Ratio × (Time Pressure)^(1/Time Decay Power)
- Default base sale ratio: 0.2 (20% of position)
- Time decay power: 2 (quadratic decay)

Enhancement adjustments:
- Trend boost coefficient: 0.4
- Volatility dampening: 0.2 (reduce quantity by 20% when volatility high)
- Liquidity protection: Maintain minimum 10% position reserve

Constraints:
- Maximum single order: 20 units (or configurable)
- Minimum remaining position: Position × 0.1

**Position Management:**
- Initial position tracking (default: 100 units)
- Remaining position updates after each trade
- Trade history logging with metadata
- Position ratio calculation for risk checks

#### 5. Risk Management System

**Pre-Trade Risk Controls:**

Multi-layer checking mechanism (chain of responsibility pattern):

1. **Volatility Risk Checker**
   - Warning threshold: 10% intraday volatility
   - Red-line threshold: 15% intraday volatility
   - Action: Reduce quantity by 50% at warning, block at red-line
   - Risk level: 2 (warning), 3 (red-line)

2. **Liquidity Risk Checker**
   - Threshold: Market depth < 70% of normal
   - Action: Reduce quantity by 40%
   - Risk level: 1

3. **Concentration Risk Checker** (for buying scenarios)
   - Limit: Maximum 30% position concentration
   - Action: Cap new position additions to maintain limit
   - Risk level: 1-2 based on severity

4. **Compliance Checker**
   - Trading hours validation
   - Single trade limit: 200 units maximum
   - Action: Adjust quantity or block trade
   - Risk level: 2-3 based on violation type

**Risk Response:**
- Approved: Pass to execution with possible quantity adjustment
- Rejected: Block trade with detailed reason
- Risk level scoring: 0 (no risk) to 3 (critical)

**Post-Trade Audit:**
- Market impact assessment
- Risk state snapshot (volatility, liquidity, concentration)
- Trade execution quality metrics
- Compliance verification

#### 6. Market Signal Integration

**Unified Signal Model:**

Standardized signal structure across all components:
- Direction: 1 (bullish), -1 (bearish), 0 (neutral)
- Trend strength: -1.0 to 1.0 (continuous scale)
- Volatility: 0.0 to 1.0 (normalized)
- Time pressure: 0.0 to 1.0 (session progress)
- Signal strength: 0.0 to 1.0 (composite indicator)
- Confidence: 0.0 to 1.0 (reliability estimate)
- Anomalies: List of detected anomalies with severity
- Metadata: Extensible dictionary for additional context

**Signal Synthesis:**

Multi-factor weighted aggregation:
- Technical weight: 0.35
- Sentiment weight: 0.40
- Volatility weight: 0.15
- Time pressure weight: -0.10 (negative correlation)

Confidence calculation considers:
- Trend consistency (40%)
- Volatility stability (30%)
- Data completeness (30%)

Anomaly override mechanism:
- Severe anomalies (severity > 0.7) trigger conservative strategy
- Sets final score to -1.0 (defensive posture)

#### 7. Simulation and Visualization

**Market Simulator:**
- Price generation with configurable trend modes (upward, downward, fluctuating)
- Realistic noise injection with appropriate statistical properties
- Cyclical component modeling
- Multi-timeframe data generation respecting frequency constraints

**Visualization Components:**
- Real-time price chart with trend line overlay
- Trading volume adjustment display
- Dual-panel layout for price and strategy metrics
- Color-coded console output for different signal types
- Animation support for time-series evolution

**Performance Metrics:**
- Execution price tracking
- Slippage estimation
- Position turnover rate
- Average holding period per trade batch

## Non-Functional Requirements

### Performance

**Latency Requirements:**
- Data processing latency: < 100ms per update cycle
- Strategy decision latency: < 50ms
- Risk check latency: < 20ms per checker
- Total system latency: < 200ms end-to-end

**Throughput:**
- Support 500+ data points per second across all instruments
- Handle burst data with buffering (up to 1000 points)

**Memory Management:**
- Bounded historical data storage (default: 390 minutes for HSI)
- Automatic old data eviction using deque structures
- Maximum memory footprint: 500MB for core system

### Reliability

**Data Quality:**
- Graceful degradation when data insufficient (return neutral signals)
- Fallback mechanisms for missing features
- Validation of all input data with clear error messages

**Error Handling:**
- Comprehensive exception catching at all module boundaries
- Logging of all errors with context information
- Recovery strategies for transient failures

**System Stability:**
- No memory leaks in long-running operations
- Proper resource cleanup (file handles, network connections)
- Thread-safety for concurrent data updates (if applicable)

### Maintainability

**Code Organization:**
- Clear separation of concerns (data, analysis, strategy, risk, execution)
- Modular architecture with well-defined interfaces
- Minimal coupling between components
- Dependency injection for testability

**Configuration Management:**
- Centralized configuration classes
- Environment-specific parameter overrides
- Runtime configuration validation
- Clear documentation of all parameters

**Documentation:**
- Docstrings for all public methods with parameter and return types
- High-level architecture documentation
- Decision rationale for key design choices
- Usage examples for each major component

**Testing:**
- Unit tests for all core algorithms
- Integration tests for data flow
- Scenario-based tests (bull market, bear market, high volatility)
- Edge case coverage (minimal data, anomalies, boundary conditions)
- Test coverage target: > 80%

### Scalability

**Extensibility:**
- Plugin architecture for new strategy types
- Easy addition of new technical indicators
- Configurable risk checker chain
- Support for additional data sources

**Multi-Instrument Support:**
- Generic data model supporting various instruments
- Symbol-based routing for instrument-specific logic
- Centralized instrument metadata registry

## Data Models

### Core Data Structures

#### Market Data
- symbol: Instrument identifier (HSI, HSFI, VHSI, HSCAT100)
- timestamp: ISO format datetime string
- current: Current price (float)
- high: Period high price (optional, float)
- low: Period low price (optional, float)
- turnover: Trading volume/turnover (optional, float)

#### Market Signal
- direction: Trading direction (-1, 0, 1)
- trend_strength: Trend magnitude (-1.0 to 1.0)
- volatility: Normalized volatility (0.0 to 1.0)
- time_pressure: Session progress (0.0 to 1.0)
- strength: Overall signal strength (0.0 to 1.0)
- confidence: Reliability score (0.0 to 1.0)
- price: Reference price (float)
- anomalies: List of anomaly dictionaries
- metadata: Extensible key-value pairs
- timestamp: ISO format datetime

#### Trading Signal/Order
- strategy_type: Strategy identifier (trend_following, time_urgency, mean_reversion, default)
- action: Order action (BUY, SELL, HOLD)
- quantity: Order size (integer units)
- price: Target price or price strategy descriptor
- price_strategy: Pricing approach (aggressive, optimistic, normal, cautious, urgent)
- timestamp: ISO format datetime
- rationale: Human-readable decision explanation
- metadata: Additional order context

#### Risk Assessment
- approved: Boolean approval status
- adjusted_qty: Modified quantity (integer, can be 0)
- reject_reason: Explanation if rejected (string or null)
- risk_level: Severity score (0-3 integer)

#### Configuration Models
- Strategy configuration: Initial units, time windows, thresholds, adjustment factors
- Analyzer configuration: Data windows, weights, prediction horizons, anomaly thresholds
- Risk configuration: Volatility limits, liquidity thresholds, concentration limits, compliance rules

### Data Flow Architecture

```mermaid
graph TB
    A[Market Data Sources] -->|Raw Data| B[Data Preprocessor]
    B -->|Aligned Data| C[Feature Engineer]
    C -->|Features| D[Market Analyzer]
    C -->|Features| E[Predictive Models]
    D -->|Base Signals| F[Signal Synthesizer]
    E -->|Predictions| F
    F -->|Unified Signal| G[Strategy Engine]
    G -->|Order Request| H[Risk Manager]
    H -->|Approved Order| I[Order Executor/Simulator]
    I -->|Execution Result| J[Position Manager]
    J -->|Position Update| G
    H -->|Risk State| K[Audit Logger]
    D -->|Anomaly Alerts| F
```

### Component Interaction Patterns

**Data Processing Pipeline:**
1. Data Preprocessor receives multi-frequency raw data
2. Aligns timestamps to common frequency baseline
3. Handles missing data through interpolation
4. Outputs unified DataFrame with hierarchical columns

**Analysis Flow:**
1. Feature Engineer computes technical, volatility, and cross-market indicators
2. Technical Analyzer generates trend and momentum signals
3. Sentiment Analyzer processes news data
4. Volatility Calculator computes risk metrics
5. Anomaly Detector identifies market irregularities
6. Predictor generates multi-horizon forecasts
7. Synthesizer combines all signals with configurable weights

**Strategy Execution Flow:**
1. Strategy Engine receives unified market signal
2. Identifies dominant strategy type via priority rules
3. Calculates base order quantity
4. Applies strategy-specific enhancements
5. Applies risk adjustments (volatility, liquidity)
6. Generates order with pricing strategy
7. Updates internal position tracking

**Risk Management Flow:**
1. Pre-trade request constructed with order and market context
2. Each risk checker evaluates in sequence
3. First blocking condition stops chain and rejects order
4. Non-blocking conditions accumulate adjustments
5. Final response contains approved quantity and risk level
6. Post-trade audit captures execution metrics

## Technical Architecture

### Module Organization

**Recommended Package Structure:**

```
hangsengindex/
├── core/
│   ├── models.py          # Data models (MarketData, MarketSignal, etc.)
│   └── constants.py       # System-wide constants
├── data/
│   ├── preprocessor.py    # Multi-frequency data alignment
│   ├── features.py        # Feature engineering
│   └── sources.py         # Data source interfaces
├── analysis/
│   ├── technical.py       # Technical indicators
│   ├── sentiment.py       # News sentiment analysis
│   ├── volatility.py      # Volatility calculations
│   ├── anomaly.py         # Anomaly detection
│   ├── predictor.py       # Prediction models
│   └── analyzer.py        # Main analysis orchestrator
├── strategy/
│   ├── base.py            # Base strategy interface
│   ├── trend.py           # Trend following strategy
│   ├── timing.py          # Time urgency strategy
│   ├── reversion.py       # Mean reversion strategy
│   └── engine.py          # Strategy selection and execution
├── risk/
│   ├── checkers.py        # Individual risk checkers
│   ├── engine.py          # Risk evaluation orchestrator
│   └── config.py          # Risk parameters
├── execution/
│   ├── simulator.py       # Market simulator for testing
│   └── position.py        # Position management
├── visualization/
│   ├── charts.py          # Charting components
│   └── console.py         # Console output formatting
└── config/
    ├── base.py            # Base configuration
    └── environments.py    # Environment-specific configs
```

### Technology Recommendations

**Core Dependencies:**
- pandas: Time series data manipulation and alignment
- numpy: Numerical computations and array operations
- dataclasses or pydantic: Type-safe data models with validation
- logging: Structured logging framework

**Analysis Libraries:**
- ta-lib or pandas_ta: Technical indicators
- scikit-learn: Linear regression, feature scaling
- statsmodels: Statistical models (OLS regression)

**Advanced ML (Optional):**
- torch: LSTM neural networks for time series
- prophet: Seasonal decomposition and forecasting

**Testing:**
- unittest or pytest: Unit and integration testing
- unittest.mock: Mocking external dependencies

**Visualization:**
- matplotlib: Chart generation
- colorama: Console color formatting

**Development Tools:**
- type hints (typing module): Static type checking
- black/autopep8: Code formatting
- pylint/flake8: Code quality checks

### Configuration Management

**Hierarchical Configuration:**

Base configuration with sensible defaults:
- System-wide parameters (frequencies, windows, buffer sizes)
- Algorithm parameters (thresholds, weights, decay rates)
- Risk limits (volatility, liquidity, concentration)

Environment-specific overrides:
- Development: Relaxed thresholds, verbose logging
- Testing: Deterministic random seeds, fast execution
- Production: Strict validation, performance optimization

**Configuration Loading:**
- Support for file-based configuration (JSON, YAML, or TOML)
- Environment variable overrides
- Runtime parameter validation with clear error messages
- Immutable configuration objects after initialization

### Error Handling Strategy

**Exception Hierarchy:**
- Base custom exception: TradingSystemError
- Specialized exceptions: DataQualityError, StrategyError, RiskViolationError, ConfigurationError

**Error Recovery:**
- Data errors: Log warning, use fallback values, return neutral signals
- Strategy errors: Log error, default to conservative strategy
- Risk errors: Block trade, log critical alert
- Configuration errors: Fail fast at initialization

**Logging Levels:**
- DEBUG: Detailed parameter values, intermediate calculations
- INFO: Normal operation milestones, trade decisions
- WARNING: Degraded operation, data issues, minor anomalies
- ERROR: Strategy failures, risk violations
- CRITICAL: System-level failures requiring intervention

## Testing Strategy

### Unit Testing Requirements

**Data Processing Tests:**
- Multi-frequency alignment correctness
- Interpolation method validation
- Missing data handling
- Holiday filtering
- Edge cases: empty data, single data point, duplicate timestamps

**Feature Engineering Tests:**
- Technical indicator calculations against known values
- Volatility metric accuracy
- Correlation computation
- Feature completeness validation
- Numerical stability (NaN, infinity handling)

**Analysis Module Tests:**
- Trend detection across different patterns
- Sentiment scoring with various keyword combinations
- Anomaly detection sensitivity
- Prediction model basic sanity checks
- Signal synthesis with different weight configurations

**Strategy Tests:**
- Strategy type identification logic
- Quantity calculation formulas
- Enhancement adjustments
- Risk dampening effects
- Position updates and tracking
- Each strategy type with representative market conditions

**Risk Management Tests:**
- Each risk checker in isolation
- Checker chain behavior
- Blocking vs. non-blocking conditions
- Quantity adjustment calculations
- Compliance rule enforcement
- Post-trade audit data capture

### Integration Testing

**End-to-End Scenarios:**
- Bull market scenario: Continuous upward price movement
- Bear market scenario: Downward trending prices
- High volatility scenario: Large price swings triggering risk controls
- Low liquidity scenario: Reduced trading volume affecting order sizing
- News-driven scenario: Sentiment changes driving strategy shifts
- Time pressure scenario: End-of-session urgency strategy activation
- Anomaly scenario: Price gaps and volatility spikes

**Data Flow Tests:**
- Complete pipeline from raw data to order generation
- Signal propagation through all components
- Configuration changes affecting behavior
- Multi-batch processing with state persistence

### Performance Testing

**Latency Benchmarks:**
- Process 1000 data points and measure end-to-end latency
- Identify bottlenecks through profiling
- Optimize critical paths to meet < 200ms requirement

**Memory Profiling:**
- Long-running simulation (24+ hours simulated time)
- Monitor memory growth and identify leaks
- Verify bounded data structure sizes

**Stress Testing:**
- Burst data arrival (1000 points simultaneously)
- Rapid strategy switches
- Concurrent risk checks

## Migration Strategy

### Phase 1: Core Infrastructure
- Implement unified data models
- Build data preprocessing pipeline
- Create configuration framework
- Establish logging infrastructure
- Set up testing framework

### Phase 2: Analysis Foundation
- Port technical indicator calculations
- Implement volatility metrics
- Build sentiment analyzer
- Create anomaly detector
- Develop basic predictive models

### Phase 3: Strategy Layer
- Implement base strategy interface
- Port each strategy type
- Build strategy selection engine
- Create position manager
- Develop order generation logic

### Phase 4: Risk and Execution
- Implement risk checker chain
- Build risk engine orchestrator
- Create market simulator
- Develop execution interface
- Add post-trade audit

### Phase 5: Advanced Features
- Integrate ML-based predictors (LSTM, Prophet)
- Add visualization components
- Implement performance analytics
- Create monitoring dashboards
- Build backtesting framework

### Phase 6: Optimization and Hardening
- Performance profiling and optimization
- Comprehensive integration testing
- Documentation completion
- Production readiness review
- Deployment automation

## Key Decision Points

### Design Choices Requiring User Input

1. **Architecture Style**
   - Option A: Monolithic single-process application
   - Option B: Microservices with message queue (Kafka/RabbitMQ)
   - Option C: Event-driven architecture with asyncio

2. **Data Storage**
   - Option A: In-memory only (restart loses state)
   - Option B: SQLite for lightweight persistence
   - Option C: TimescaleDB/InfluxDB for time-series optimization
   - Option D: Redis for high-performance caching

3. **ML Model Complexity**
   - Option A: Simple statistical models only (linear regression, moving averages)
   - Option B: Include LSTM and Prophet for advanced predictions
   - Option C: Ensemble approach combining multiple model types

4. **Execution Mode**
   - Option A: Simulation only (paper trading)
   - Option B: Simulation with broker API integration preparation
   - Option C: Full live trading support with failsafes

5. **Real-time vs. Batch**
   - Option A: Pure real-time streaming architecture
   - Option B: Micro-batching (e.g., process every 2 seconds)
   - Option C: Hybrid with both modes supported

6. **Deployment Target**
   - Option A: Standalone desktop application
   - Option B: Cloud-native deployment (AWS/Azure/GCP)
   - Option C: On-premise server deployment
   - Option D: Edge deployment (low-latency requirements)

## Risk and Constraints

### Technical Risks
- Market data feed reliability and latency variations
- Model accuracy degradation in unprecedented market conditions
- System latency exceeding decision window during high volatility
- Memory constraints with extended historical data requirements

### Mitigation Strategies
- Implement data feed redundancy and failover mechanisms
- Continuous model monitoring and retraining procedures
- Performance budgets and circuit breakers for latency spikes
- Configurable data retention policies with automatic pruning

### Known Limitations
- News sentiment analysis limited to predefined keyword lists (no NLP)
- Linear regression as baseline predictor (limited non-linear pattern capture)
- Simulation lacks realistic market microstructure (order book dynamics)
- No multi-asset portfolio optimization (single instrument focus)

### Compliance Considerations
- Trading hour enforcement to prevent unauthorized out-of-hours activity
- Position limit validation to comply with exchange rules
- Audit trail for all trading decisions and risk overrides
- Circuit breakers for extreme market movements

## Glossary

**HSI**: Hang Seng Index - Main stock market index for Hong Kong Stock Exchange
**HSFI**: Hang Seng Index Futures - Derivative contract based on HSI
**VHSI**: Volatility Index - Measure of implied volatility in HSI options
**HSCAT100**: Hang Seng Category 100 - Subset index tracking largest 100 companies

**Trend Strength**: Normalized measure (-1.0 to 1.0) of price momentum direction
**Time Pressure**: Ratio (0.0 to 1.0) of elapsed trading time to total session duration
**Volatility Z-Score**: Standardized volatility measure relative to historical mean
**Futures Premium**: Price difference between futures and spot index

**Strategy Types**:
- Trend Following: Momentum-based approach amplifying positions in trend direction
- Mean Reversion: Counter-trend strategy assuming price returns to average
- Time Urgency: Deadline-driven liquidation strategy
- Default: Baseline gradual position reduction

**Risk Levels**:
- 0: No identified risk
- 1: Minor risk requiring monitoring
- 2: Moderate risk requiring order adjustment
- 3: Critical risk requiring trade blocking

**Price Strategies**:
- Aggressive: Accept higher slippage for faster execution
- Optimistic: Aim for better prices with moderate urgency
- Normal: Standard execution balancing price and timing
- Cautious: Prioritize price over speed
- Urgent: Immediate execution regardless of price impact

## Appendix

### Reference Implementations

**Simple Slope-Based System** (working/HSISlopeAnalyzer.py):
- Linear regression trend detection
- Basic upward/downward/fluctuating classification
- Foundation for more complex strategies

**Multi-Factor Analysis System** (Analyzer.py):
- Comprehensive signal synthesis
- Multiple sub-analyzers with weighted aggregation
- Anomaly detection integration
- Multi-horizon prediction

**Enhanced Strategy System** (Strategy.py):
- Priority-based strategy selection
- Dynamic quantity adjustment
- Risk-aware position management
- Price strategy optimization

**Comprehensive Risk Management** (RiskManager.py):
- Multi-layer risk checking
- Configurable thresholds and responses
- Pre-trade and post-trade workflows
- Compliance enforcement

**Advanced ML System** (codecup.py):
- LSTM neural network predictor
- Prophet seasonal decomposition
- XGBoost anomaly detection
- Q-learning strategy optimization

### Configuration Examples

Minimal configuration for development:
- Initial position: 100 units
- Time window: 600 seconds (10 minutes)
- Base sale ratio: 0.2 (20% per decision)
- Volatility threshold: 10%
- Trend threshold: 0.3 points/second

Production-grade configuration:
- Initial position: 1000 units
- Time window: 23400 seconds (6.5 hours full session)
- Base sale ratio: 0.1 (conservative 10%)
- Volatility threshold: 8%
- Risk red-line: 15%
- Minimum correlation: 0.6
- Single trade limit: 200 units

### Performance Benchmarks

Expected performance targets:
- Data processing: 500 points/second throughput
- Feature calculation: < 50ms for full feature set
- Strategy decision: < 30ms average
- Risk check: < 10ms per checker
- Memory usage: < 300MB steady state
- Historical data: 390 minutes (23400 data points at 2-second frequency)

### Testing Data Scenarios

Bull market test data:
- HSI: 28000 base, +0.8 points/second slope, ±5 points noise
- VHSI: 20 base, low volatility
- HSFI: Positive premium (futures leading spot)
- High correlation with HSCAT100

Bear market test data:
- HSI: 28000 base, -1.2 points/second slope, ±7 points noise
- VHSI: 30 base, elevated volatility
- HSFI: Negative premium (futures lagging spot)
- Diverging correlation patterns

High volatility test data:
- HSI: Wide random walks, ±15 points noise
- VHSI: 40+ (Z-score > 3.0)
- Frequent price gaps > 1.5%
- Volume spikes and liquidity droughts

The system is designed to automate trading decisions for Hang Seng Index-related instruments through:
- Real-time market data analysis and price prediction
- Multi-strategy trading decision engine
- Risk management and compliance controls
- Position management and order execution simulation

### Current System Analysis

The existing codebase reveals several implementation approaches:

**Directory Structure Analysis:**
- `src/hangsengindex/com/working/` - Latest working implementations
- `src/hangsengindex/com/v2/` through `src/hangsengindex/com/v5/` - Historical iterations
- `src/hangsengindex/com/analyzer-backup/` - Backup versions
- `src/codecup.py` - Advanced ML-based implementation with LSTM and Prophet

**Key Observations:**
- Multiple parallel implementations with overlapping functionality
- Evolution from simple slope-based strategies to complex multi-factor models
- Inconsistent data models and interfaces between components
- Mix of simple statistical models and advanced ML approaches
- Scattered configuration and hardcoded parameters

## Functional Requirements

### Core Capabilities

#### 1. Market Data Processing

**Data Sources:**
- HSI (Hang Seng Index) - 2-second frequency
- HSFI (HSI Futures) - 15-second frequency
- VHSI (Volatility Index) - 15-second frequency
- HSCAT100 (Category Index) - 2-second frequency

**Processing Requirements:**
- Multi-frequency data alignment and resampling
- Missing data interpolation using appropriate methods (cubic spline, forward fill)
- Holiday and non-trading hour filtering
- Rolling window management for historical context
- Real-time data ingestion with configurable buffer sizes

**Data Quality Checks:**
- Price gap detection beyond threshold (default: 1.5%)
- Volatility spike identification
- Data completeness validation
- Timestamp consistency verification

#### 2. Feature Engineering

**Technical Indicators:**
- Moving Averages (MA5, MA15 or configurable periods)
- RSI (Relative Strength Index) with configurable window
- MACD (Moving Average Convergence Divergence)
- Price momentum and rate of change
- Volume ratio against historical averages

**Market Microstructure Features:**
- Futures premium/discount calculation
- Bid-ask spread analysis
- Order book depth metrics (when available)
- Market impact estimation

**Volatility Metrics:**
- Intraday volatility (short-term: 5-minute, long-term: 15-minute windows)
- Volatility ratio (short/long-term)
- Z-score normalization against historical volatility
- VHSI integration as external volatility indicator

**Cross-Market Features:**
- HSI-HSCAT100 correlation (rolling 30-period)
- Futures basis and term structure
- Cross-asset momentum divergence

**Time-Based Features:**
- Trading session progress (0.0 to 1.0)
- Time pressure calculation based on position liquidation deadline
- Intraday seasonal patterns
- Trading hours validation (morning: 09:30-11:30, afternoon: 13:00-16:00)

#### 3. Market Analysis Engine

**Trend Detection:**
- Linear regression-based slope calculation
- Trend classification: upward, downward, fluctuating
- Trend strength quantification (-1.0 to 1.0 scale)
- Trend consistency measurement across multiple timeframes
- Configurable trend threshold (default: 0.3 points/second)

**Sentiment Analysis:**
- News keyword extraction and weighting
- Sentiment scoring with temporal decay
- Keyword categories:
  - Positive: 暴涨 (0.9), 利好 (0.8), 突破 (0.7), 买入 (0.85)
  - Negative: 暴跌 (-1.0), 利空 (-0.9), 破位 (-0.8), 卖出 (-0.9), 战争 (-1.0), 关税 (-0.9), Trump (-0.8)
- Time-based sentiment decay (default: 0.95 per hour)
- Aggregation using hyperbolic tangent normalization

**Anomaly Detection:**
- Price jump detection with configurable threshold
- Volatility spike identification
- Liquidity drought warnings
- Volume anomaly detection
- Severity scoring (0.0 to 1.0)

**Predictive Models:**

Multi-horizon prediction framework:
- Short-term (5-minute): Technical indicators + sentiment
- Medium-term (15-minute): Technical + volatility adjustment
- Long-term (60-minute): Mean reversion with sentiment

Prediction approaches (system should support multiple):
- Linear regression with standardized features
- LSTM-based time series prediction (optional advanced feature)
- Prophet for seasonal pattern correction (optional advanced feature)
- Hybrid ensemble combining multiple models

#### 4. Trading Strategy Engine

**Strategy Types:**

The system implements a priority-based strategy selection:

1. **Trend Following Strategy**
   - Activation condition: Trend strength > 0.7
   - Position adjustment: Base quantity × (1 + 0.4 × direction)
   - Minimum boost: 1.5× base quantity
   - Price strategy: Aggressive (low volatility) or Optimistic (normal volatility)

2. **Time Urgency Strategy**
   - Activation condition: Time pressure > 0.9
   - Position adjustment: Sell 30% of remaining position
   - Price strategy: Urgent execution
   - Overrides volatility dampening

3. **Mean Reversion Strategy**
   - Activation condition: Volatility in range [0.3, 0.5] AND trend strength < 0.4
   - Position adjustment: 80% of base quantity
   - Price strategy: Normal pricing

4. **Default Strategy**
   - Fallback when no specific conditions met
   - Position adjustment: Base quantity (20% of position)
   - Price strategy: Cautious (high volatility) or Normal (otherwise)

**Order Generation:**

Base quantity calculation:
- Formula: Position × Base Sale Ratio × (Time Pressure)^(1/Time Decay Power)
- Default base sale ratio: 0.2 (20% of position)
- Time decay power: 2 (quadratic decay)

Enhancement adjustments:
- Trend boost coefficient: 0.4
- Volatility dampening: 0.2 (reduce quantity by 20% when volatility high)
- Liquidity protection: Maintain minimum 10% position reserve

Constraints:
- Maximum single order: 20 units (or configurable)
- Minimum remaining position: Position × 0.1

**Position Management:**
- Initial position tracking (default: 100 units)
- Remaining position updates after each trade
- Trade history logging with metadata
- Position ratio calculation for risk checks

#### 5. Risk Management System

**Pre-Trade Risk Controls:**

Multi-layer checking mechanism (chain of responsibility pattern):

1. **Volatility Risk Checker**
   - Warning threshold: 10% intraday volatility
   - Red-line threshold: 15% intraday volatility
   - Action: Reduce quantity by 50% at warning, block at red-line
   - Risk level: 2 (warning), 3 (red-line)

2. **Liquidity Risk Checker**
   - Threshold: Market depth < 70% of normal
   - Action: Reduce quantity by 40%
   - Risk level: 1

3. **Concentration Risk Checker** (for buying scenarios)
   - Limit: Maximum 30% position concentration
   - Action: Cap new position additions to maintain limit
   - Risk level: 1-2 based on severity

4. **Compliance Checker**
   - Trading hours validation
   - Single trade limit: 200 units maximum
   - Action: Adjust quantity or block trade
   - Risk level: 2-3 based on violation type

**Risk Response:**
- Approved: Pass to execution with possible quantity adjustment
- Rejected: Block trade with detailed reason
- Risk level scoring: 0 (no risk) to 3 (critical)

**Post-Trade Audit:**
- Market impact assessment
- Risk state snapshot (volatility, liquidity, concentration)
- Trade execution quality metrics
- Compliance verification

#### 6. Market Signal Integration

**Unified Signal Model:**

Standardized signal structure across all components:
- Direction: 1 (bullish), -1 (bearish), 0 (neutral)
- Trend strength: -1.0 to 1.0 (continuous scale)
- Volatility: 0.0 to 1.0 (normalized)
- Time pressure: 0.0 to 1.0 (session progress)
- Signal strength: 0.0 to 1.0 (composite indicator)
- Confidence: 0.0 to 1.0 (reliability estimate)
- Anomalies: List of detected anomalies with severity
- Metadata: Extensible dictionary for additional context

**Signal Synthesis:**

Multi-factor weighted aggregation:
- Technical weight: 0.35
- Sentiment weight: 0.40
- Volatility weight: 0.15
- Time pressure weight: -0.10 (negative correlation)

Confidence calculation considers:
- Trend consistency (40%)
- Volatility stability (30%)
- Data completeness (30%)

Anomaly override mechanism:
- Severe anomalies (severity > 0.7) trigger conservative strategy
- Sets final score to -1.0 (defensive posture)

#### 7. Simulation and Visualization

**Market Simulator:**
- Price generation with configurable trend modes (upward, downward, fluctuating)
- Realistic noise injection with appropriate statistical properties
- Cyclical component modeling
- Multi-timeframe data generation respecting frequency constraints

**Visualization Components:**
- Real-time price chart with trend line overlay
- Trading volume adjustment display
- Dual-panel layout for price and strategy metrics
- Color-coded console output for different signal types
- Animation support for time-series evolution

**Performance Metrics:**
- Execution price tracking
- Slippage estimation
- Position turnover rate
- Average holding period per trade batch

## Non-Functional Requirements

### Performance

**Latency Requirements:**
- Data processing latency: < 100ms per update cycle
- Strategy decision latency: < 50ms
- Risk check latency: < 20ms per checker
- Total system latency: < 200ms end-to-end

**Throughput:**
- Support 500+ data points per second across all instruments
- Handle burst data with buffering (up to 1000 points)

**Memory Management:**
- Bounded historical data storage (default: 390 minutes for HSI)
- Automatic old data eviction using deque structures
- Maximum memory footprint: 500MB for core system

### Reliability

**Data Quality:**
- Graceful degradation when data insufficient (return neutral signals)
- Fallback mechanisms for missing features
- Validation of all input data with clear error messages

**Error Handling:**
- Comprehensive exception catching at all module boundaries
- Logging of all errors with context information
- Recovery strategies for transient failures

**System Stability:**
- No memory leaks in long-running operations
- Proper resource cleanup (file handles, network connections)
- Thread-safety for concurrent data updates (if applicable)

### Maintainability

**Code Organization:**
- Clear separation of concerns (data, analysis, strategy, risk, execution)
- Modular architecture with well-defined interfaces
- Minimal coupling between components
- Dependency injection for testability

**Configuration Management:**
- Centralized configuration classes
- Environment-specific parameter overrides
- Runtime configuration validation
- Clear documentation of all parameters

**Documentation:**
- Docstrings for all public methods with parameter and return types
- High-level architecture documentation
- Decision rationale for key design choices
- Usage examples for each major component

**Testing:**
- Unit tests for all core algorithms
- Integration tests for data flow
- Scenario-based tests (bull market, bear market, high volatility)
- Edge case coverage (minimal data, anomalies, boundary conditions)
- Test coverage target: > 80%

### Scalability

**Extensibility:**
- Plugin architecture for new strategy types
- Easy addition of new technical indicators
- Configurable risk checker chain
- Support for additional data sources

**Multi-Instrument Support:**
- Generic data model supporting various instruments
- Symbol-based routing for instrument-specific logic
- Centralized instrument metadata registry

## Data Models

### Core Data Structures

#### Market Data
- symbol: Instrument identifier (HSI, HSFI, VHSI, HSCAT100)
- timestamp: ISO format datetime string
- current: Current price (float)
- high: Period high price (optional, float)
- low: Period low price (optional, float)
- turnover: Trading volume/turnover (optional, float)

#### Market Signal
- direction: Trading direction (-1, 0, 1)
- trend_strength: Trend magnitude (-1.0 to 1.0)
- volatility: Normalized volatility (0.0 to 1.0)
- time_pressure: Session progress (0.0 to 1.0)
- strength: Overall signal strength (0.0 to 1.0)
- confidence: Reliability score (0.0 to 1.0)
- price: Reference price (float)
- anomalies: List of anomaly dictionaries
- metadata: Extensible key-value pairs
- timestamp: ISO format datetime

#### Trading Signal/Order
- strategy_type: Strategy identifier (trend_following, time_urgency, mean_reversion, default)
- action: Order action (BUY, SELL, HOLD)
- quantity: Order size (integer units)
- price: Target price or price strategy descriptor
- price_strategy: Pricing approach (aggressive, optimistic, normal, cautious, urgent)
- timestamp: ISO format datetime
- rationale: Human-readable decision explanation
- metadata: Additional order context

#### Risk Assessment
- approved: Boolean approval status
- adjusted_qty: Modified quantity (integer, can be 0)
- reject_reason: Explanation if rejected (string or null)
- risk_level: Severity score (0-3 integer)

#### Configuration Models
- Strategy configuration: Initial units, time windows, thresholds, adjustment factors
- Analyzer configuration: Data windows, weights, prediction horizons, anomaly thresholds
- Risk configuration: Volatility limits, liquidity thresholds, concentration limits, compliance rules

### Data Flow Architecture

```mermaid
graph TB
    A[Market Data Sources] -->|Raw Data| B[Data Preprocessor]
    B -->|Aligned Data| C[Feature Engineer]
    C -->|Features| D[Market Analyzer]
    C -->|Features| E[Predictive Models]
    D -->|Base Signals| F[Signal Synthesizer]
    E -->|Predictions| F
    F -->|Unified Signal| G[Strategy Engine]
    G -->|Order Request| H[Risk Manager]
    H -->|Approved Order| I[Order Executor/Simulator]
    I -->|Execution Result| J[Position Manager]
    J -->|Position Update| G
    H -->|Risk State| K[Audit Logger]
    D -->|Anomaly Alerts| F
```

### Component Interaction Patterns

**Data Processing Pipeline:**
1. Data Preprocessor receives multi-frequency raw data
2. Aligns timestamps to common frequency baseline
3. Handles missing data through interpolation
4. Outputs unified DataFrame with hierarchical columns

**Analysis Flow:**
1. Feature Engineer computes technical, volatility, and cross-market indicators
2. Technical Analyzer generates trend and momentum signals
3. Sentiment Analyzer processes news data
4. Volatility Calculator computes risk metrics
5. Anomaly Detector identifies market irregularities
6. Predictor generates multi-horizon forecasts
7. Synthesizer combines all signals with configurable weights

**Strategy Execution Flow:**
1. Strategy Engine receives unified market signal
2. Identifies dominant strategy type via priority rules
3. Calculates base order quantity
4. Applies strategy-specific enhancements
5. Applies risk adjustments (volatility, liquidity)
6. Generates order with pricing strategy
7. Updates internal position tracking

**Risk Management Flow:**
1. Pre-trade request constructed with order and market context
2. Each risk checker evaluates in sequence
3. First blocking condition stops chain and rejects order
4. Non-blocking conditions accumulate adjustments
5. Final response contains approved quantity and risk level
6. Post-trade audit captures execution metrics

## Technical Architecture

### Module Organization

**Recommended Package Structure:**

```
hangsengindex/
├── core/
│   ├── models.py          # Data models (MarketData, MarketSignal, etc.)
│   └── constants.py       # System-wide constants
├── data/
│   ├── preprocessor.py    # Multi-frequency data alignment
│   ├── features.py        # Feature engineering
│   └── sources.py         # Data source interfaces
├── analysis/
│   ├── technical.py       # Technical indicators
│   ├── sentiment.py       # News sentiment analysis
│   ├── volatility.py      # Volatility calculations
│   ├── anomaly.py         # Anomaly detection
│   ├── predictor.py       # Prediction models
│   └── analyzer.py        # Main analysis orchestrator
├── strategy/
│   ├── base.py            # Base strategy interface
│   ├── trend.py           # Trend following strategy
│   ├── timing.py          # Time urgency strategy
│   ├── reversion.py       # Mean reversion strategy
│   └── engine.py          # Strategy selection and execution
├── risk/
│   ├── checkers.py        # Individual risk checkers
│   ├── engine.py          # Risk evaluation orchestrator
│   └── config.py          # Risk parameters
├── execution/
│   ├── simulator.py       # Market simulator for testing
│   └── position.py        # Position management
├── visualization/
│   ├── charts.py          # Charting components
│   └── console.py         # Console output formatting
└── config/
    ├── base.py            # Base configuration
    └── environments.py    # Environment-specific configs
```

### Technology Recommendations

**Core Dependencies:**
- pandas: Time series data manipulation and alignment
- numpy: Numerical computations and array operations
- dataclasses or pydantic: Type-safe data models with validation
- logging: Structured logging framework

**Analysis Libraries:**
- ta-lib or pandas_ta: Technical indicators
- scikit-learn: Linear regression, feature scaling
- statsmodels: Statistical models (OLS regression)

**Advanced ML (Optional):**
- torch: LSTM neural networks for time series
- prophet: Seasonal decomposition and forecasting

**Testing:**
- unittest or pytest: Unit and integration testing
- unittest.mock: Mocking external dependencies

**Visualization:**
- matplotlib: Chart generation
- colorama: Console color formatting

**Development Tools:**
- type hints (typing module): Static type checking
- black/autopep8: Code formatting
- pylint/flake8: Code quality checks

### Configuration Management

**Hierarchical Configuration:**

Base configuration with sensible defaults:
- System-wide parameters (frequencies, windows, buffer sizes)
- Algorithm parameters (thresholds, weights, decay rates)
- Risk limits (volatility, liquidity, concentration)

Environment-specific overrides:
- Development: Relaxed thresholds, verbose logging
- Testing: Deterministic random seeds, fast execution
- Production: Strict validation, performance optimization

**Configuration Loading:**
- Support for file-based configuration (JSON, YAML, or TOML)
- Environment variable overrides
- Runtime parameter validation with clear error messages
- Immutable configuration objects after initialization

### Error Handling Strategy

**Exception Hierarchy:**
- Base custom exception: TradingSystemError
- Specialized exceptions: DataQualityError, StrategyError, RiskViolationError, ConfigurationError

**Error Recovery:**
- Data errors: Log warning, use fallback values, return neutral signals
- Strategy errors: Log error, default to conservative strategy
- Risk errors: Block trade, log critical alert
- Configuration errors: Fail fast at initialization

**Logging Levels:**
- DEBUG: Detailed parameter values, intermediate calculations
- INFO: Normal operation milestones, trade decisions
- WARNING: Degraded operation, data issues, minor anomalies
- ERROR: Strategy failures, risk violations
- CRITICAL: System-level failures requiring intervention

## Testing Strategy

### Unit Testing Requirements

**Data Processing Tests:**
- Multi-frequency alignment correctness
- Interpolation method validation
- Missing data handling
- Holiday filtering
- Edge cases: empty data, single data point, duplicate timestamps

**Feature Engineering Tests:**
- Technical indicator calculations against known values
- Volatility metric accuracy
- Correlation computation
- Feature completeness validation
- Numerical stability (NaN, infinity handling)

**Analysis Module Tests:**
- Trend detection across different patterns
- Sentiment scoring with various keyword combinations
- Anomaly detection sensitivity
- Prediction model basic sanity checks
- Signal synthesis with different weight configurations

**Strategy Tests:**
- Strategy type identification logic
- Quantity calculation formulas
- Enhancement adjustments
- Risk dampening effects
- Position updates and tracking
- Each strategy type with representative market conditions

**Risk Management Tests:**
- Each risk checker in isolation
- Checker chain behavior
- Blocking vs. non-blocking conditions
- Quantity adjustment calculations
- Compliance rule enforcement
- Post-trade audit data capture

### Integration Testing

**End-to-End Scenarios:**
- Bull market scenario: Continuous upward price movement
- Bear market scenario: Downward trending prices
- High volatility scenario: Large price swings triggering risk controls
- Low liquidity scenario: Reduced trading volume affecting order sizing
- News-driven scenario: Sentiment changes driving strategy shifts
- Time pressure scenario: End-of-session urgency strategy activation
- Anomaly scenario: Price gaps and volatility spikes

**Data Flow Tests:**
- Complete pipeline from raw data to order generation
- Signal propagation through all components
- Configuration changes affecting behavior
- Multi-batch processing with state persistence

### Performance Testing

**Latency Benchmarks:**
- Process 1000 data points and measure end-to-end latency
- Identify bottlenecks through profiling
- Optimize critical paths to meet < 200ms requirement

**Memory Profiling:**
- Long-running simulation (24+ hours simulated time)
- Monitor memory growth and identify leaks
- Verify bounded data structure sizes

**Stress Testing:**
- Burst data arrival (1000 points simultaneously)
- Rapid strategy switches
- Concurrent risk checks

## Migration Strategy

### Phase 1: Core Infrastructure
- Implement unified data models
- Build data preprocessing pipeline
- Create configuration framework
- Establish logging infrastructure
- Set up testing framework

### Phase 2: Analysis Foundation
- Port technical indicator calculations
- Implement volatility metrics
- Build sentiment analyzer
- Create anomaly detector
- Develop basic predictive models

### Phase 3: Strategy Layer
- Implement base strategy interface
- Port each strategy type
- Build strategy selection engine
- Create position manager
- Develop order generation logic

### Phase 4: Risk and Execution
- Implement risk checker chain
- Build risk engine orchestrator
- Create market simulator
- Develop execution interface
- Add post-trade audit

### Phase 5: Advanced Features
- Integrate ML-based predictors (LSTM, Prophet)
- Add visualization components
- Implement performance analytics
- Create monitoring dashboards
- Build backtesting framework

### Phase 6: Optimization and Hardening
- Performance profiling and optimization
- Comprehensive integration testing
- Documentation completion
- Production readiness review
- Deployment automation

## Key Decision Points

### Design Choices Requiring User Input

1. **Architecture Style**
   - Option A: Monolithic single-process application
   - Option B: Microservices with message queue (Kafka/RabbitMQ)
   - Option C: Event-driven architecture with asyncio

2. **Data Storage**
   - Option A: In-memory only (restart loses state)
   - Option B: SQLite for lightweight persistence
   - Option C: TimescaleDB/InfluxDB for time-series optimization
   - Option D: Redis for high-performance caching

3. **ML Model Complexity**
   - Option A: Simple statistical models only (linear regression, moving averages)
   - Option B: Include LSTM and Prophet for advanced predictions
   - Option C: Ensemble approach combining multiple model types

4. **Execution Mode**
   - Option A: Simulation only (paper trading)
   - Option B: Simulation with broker API integration preparation
   - Option C: Full live trading support with failsafes

5. **Real-time vs. Batch**
   - Option A: Pure real-time streaming architecture
   - Option B: Micro-batching (e.g., process every 2 seconds)
   - Option C: Hybrid with both modes supported

6. **Deployment Target**
   - Option A: Standalone desktop application
   - Option B: Cloud-native deployment (AWS/Azure/GCP)
   - Option C: On-premise server deployment
   - Option D: Edge deployment (low-latency requirements)

## Risk and Constraints

### Technical Risks
- Market data feed reliability and latency variations
- Model accuracy degradation in unprecedented market conditions
- System latency exceeding decision window during high volatility
- Memory constraints with extended historical data requirements

### Mitigation Strategies
- Implement data feed redundancy and failover mechanisms
- Continuous model monitoring and retraining procedures
- Performance budgets and circuit breakers for latency spikes
- Configurable data retention policies with automatic pruning

### Known Limitations
- News sentiment analysis limited to predefined keyword lists (no NLP)
- Linear regression as baseline predictor (limited non-linear pattern capture)
- Simulation lacks realistic market microstructure (order book dynamics)
- No multi-asset portfolio optimization (single instrument focus)

### Compliance Considerations
- Trading hour enforcement to prevent unauthorized out-of-hours activity
- Position limit validation to comply with exchange rules
- Audit trail for all trading decisions and risk overrides
- Circuit breakers for extreme market movements

## Glossary

**HSI**: Hang Seng Index - Main stock market index for Hong Kong Stock Exchange
**HSFI**: Hang Seng Index Futures - Derivative contract based on HSI
**VHSI**: Volatility Index - Measure of implied volatility in HSI options
**HSCAT100**: Hang Seng Category 100 - Subset index tracking largest 100 companies

**Trend Strength**: Normalized measure (-1.0 to 1.0) of price momentum direction
**Time Pressure**: Ratio (0.0 to 1.0) of elapsed trading time to total session duration
**Volatility Z-Score**: Standardized volatility measure relative to historical mean
**Futures Premium**: Price difference between futures and spot index

**Strategy Types**:
- Trend Following: Momentum-based approach amplifying positions in trend direction
- Mean Reversion: Counter-trend strategy assuming price returns to average
- Time Urgency: Deadline-driven liquidation strategy
- Default: Baseline gradual position reduction

**Risk Levels**:
- 0: No identified risk
- 1: Minor risk requiring monitoring
- 2: Moderate risk requiring order adjustment
- 3: Critical risk requiring trade blocking

**Price Strategies**:
- Aggressive: Accept higher slippage for faster execution
- Optimistic: Aim for better prices with moderate urgency
- Normal: Standard execution balancing price and timing
- Cautious: Prioritize price over speed
- Urgent: Immediate execution regardless of price impact

## Appendix

### Reference Implementations

**Simple Slope-Based System** (working/HSISlopeAnalyzer.py):
- Linear regression trend detection
- Basic upward/downward/fluctuating classification
- Foundation for more complex strategies

**Multi-Factor Analysis System** (Analyzer.py):
- Comprehensive signal synthesis
- Multiple sub-analyzers with weighted aggregation
- Anomaly detection integration
- Multi-horizon prediction

**Enhanced Strategy System** (Strategy.py):
- Priority-based strategy selection
- Dynamic quantity adjustment
- Risk-aware position management
- Price strategy optimization

**Comprehensive Risk Management** (RiskManager.py):
- Multi-layer risk checking
- Configurable thresholds and responses
- Pre-trade and post-trade workflows
- Compliance enforcement

**Advanced ML System** (codecup.py):
- LSTM neural network predictor
- Prophet seasonal decomposition
- XGBoost anomaly detection
- Q-learning strategy optimization

### Configuration Examples

Minimal configuration for development:
- Initial position: 100 units
- Time window: 600 seconds (10 minutes)
- Base sale ratio: 0.2 (20% per decision)
- Volatility threshold: 10%
- Trend threshold: 0.3 points/second

Production-grade configuration:
- Initial position: 1000 units
- Time window: 23400 seconds (6.5 hours full session)
- Base sale ratio: 0.1 (conservative 10%)
- Volatility threshold: 8%
- Risk red-line: 15%
- Minimum correlation: 0.6
- Single trade limit: 200 units

### Performance Benchmarks

Expected performance targets:
- Data processing: 500 points/second throughput
- Feature calculation: < 50ms for full feature set
- Strategy decision: < 30ms average
- Risk check: < 10ms per checker
- Memory usage: < 300MB steady state
- Historical data: 390 minutes (23400 data points at 2-second frequency)

### Testing Data Scenarios

Bull market test data:
- HSI: 28000 base, +0.8 points/second slope, ±5 points noise
- VHSI: 20 base, low volatility
- HSFI: Positive premium (futures leading spot)
- High correlation with HSCAT100

Bear market test data:
- HSI: 28000 base, -1.2 points/second slope, ±7 points noise
- VHSI: 30 base, elevated volatility
- HSFI: Negative premium (futures lagging spot)
- Diverging correlation patterns

High volatility test data:
- HSI: Wide random walks, ±15 points noise
- VHSI: 40+ (Z-score > 3.0)
- Frequent price gaps > 1.5%
- Volume spikes and liquidity droughts

The system is designed to automate trading decisions for Hang Seng Index-related instruments through:
- Real-time market data analysis and price prediction
- Multi-strategy trading decision engine
- Risk management and compliance controls
- Position management and order execution simulation

### Current System Analysis

The existing codebase reveals several implementation approaches:

**Directory Structure Analysis:**
- `src/hangsengindex/com/working/` - Latest working implementations
- `src/hangsengindex/com/v2/` through `src/hangsengindex/com/v5/` - Historical iterations
- `src/hangsengindex/com/analyzer-backup/` - Backup versions
- `src/codecup.py` - Advanced ML-based implementation with LSTM and Prophet

**Key Observations:**
- Multiple parallel implementations with overlapping functionality
- Evolution from simple slope-based strategies to complex multi-factor models
- Inconsistent data models and interfaces between components
- Mix of simple statistical models and advanced ML approaches
- Scattered configuration and hardcoded parameters

## Functional Requirements

### Core Capabilities

#### 1. Market Data Processing

**Data Sources:**
- HSI (Hang Seng Index) - 2-second frequency
- HSFI (HSI Futures) - 15-second frequency
- VHSI (Volatility Index) - 15-second frequency
- HSCAT100 (Category Index) - 2-second frequency

**Processing Requirements:**
- Multi-frequency data alignment and resampling
- Missing data interpolation using appropriate methods (cubic spline, forward fill)
- Holiday and non-trading hour filtering
- Rolling window management for historical context
- Real-time data ingestion with configurable buffer sizes

**Data Quality Checks:**
- Price gap detection beyond threshold (default: 1.5%)
- Volatility spike identification
- Data completeness validation
- Timestamp consistency verification

#### 2. Feature Engineering

**Technical Indicators:**
- Moving Averages (MA5, MA15 or configurable periods)
- RSI (Relative Strength Index) with configurable window
- MACD (Moving Average Convergence Divergence)
- Price momentum and rate of change
- Volume ratio against historical averages

**Market Microstructure Features:**
- Futures premium/discount calculation
- Bid-ask spread analysis
- Order book depth metrics (when available)
- Market impact estimation

**Volatility Metrics:**
- Intraday volatility (short-term: 5-minute, long-term: 15-minute windows)
- Volatility ratio (short/long-term)
- Z-score normalization against historical volatility
- VHSI integration as external volatility indicator

**Cross-Market Features:**
- HSI-HSCAT100 correlation (rolling 30-period)
- Futures basis and term structure
- Cross-asset momentum divergence

**Time-Based Features:**
- Trading session progress (0.0 to 1.0)
- Time pressure calculation based on position liquidation deadline
- Intraday seasonal patterns
- Trading hours validation (morning: 09:30-11:30, afternoon: 13:00-16:00)

#### 3. Market Analysis Engine

**Trend Detection:**
- Linear regression-based slope calculation
- Trend classification: upward, downward, fluctuating
- Trend strength quantification (-1.0 to 1.0 scale)
- Trend consistency measurement across multiple timeframes
- Configurable trend threshold (default: 0.3 points/second)

**Sentiment Analysis:**
- News keyword extraction and weighting
- Sentiment scoring with temporal decay
- Keyword categories:
  - Positive: 暴涨 (0.9), 利好 (0.8), 突破 (0.7), 买入 (0.85)
  - Negative: 暴跌 (-1.0), 利空 (-0.9), 破位 (-0.8), 卖出 (-0.9), 战争 (-1.0), 关税 (-0.9), Trump (-0.8)
- Time-based sentiment decay (default: 0.95 per hour)
- Aggregation using hyperbolic tangent normalization

**Anomaly Detection:**
- Price jump detection with configurable threshold
- Volatility spike identification
- Liquidity drought warnings
- Volume anomaly detection
- Severity scoring (0.0 to 1.0)

**Predictive Models:**

Multi-horizon prediction framework:
- Short-term (5-minute): Technical indicators + sentiment
- Medium-term (15-minute): Technical + volatility adjustment
- Long-term (60-minute): Mean reversion with sentiment

Prediction approaches (system should support multiple):
- Linear regression with standardized features
- LSTM-based time series prediction (optional advanced feature)
- Prophet for seasonal pattern correction (optional advanced feature)
- Hybrid ensemble combining multiple models

#### 4. Trading Strategy Engine

**Strategy Types:**

The system implements a priority-based strategy selection:

1. **Trend Following Strategy**
   - Activation condition: Trend strength > 0.7
   - Position adjustment: Base quantity × (1 + 0.4 × direction)
   - Minimum boost: 1.5× base quantity
   - Price strategy: Aggressive (low volatility) or Optimistic (normal volatility)

2. **Time Urgency Strategy**
   - Activation condition: Time pressure > 0.9
   - Position adjustment: Sell 30% of remaining position
   - Price strategy: Urgent execution
   - Overrides volatility dampening

3. **Mean Reversion Strategy**
   - Activation condition: Volatility in range [0.3, 0.5] AND trend strength < 0.4
   - Position adjustment: 80% of base quantity
   - Price strategy: Normal pricing

4. **Default Strategy**
   - Fallback when no specific conditions met
   - Position adjustment: Base quantity (20% of position)
   - Price strategy: Cautious (high volatility) or Normal (otherwise)

**Order Generation:**

Base quantity calculation:
- Formula: Position × Base Sale Ratio × (Time Pressure)^(1/Time Decay Power)
- Default base sale ratio: 0.2 (20% of position)
- Time decay power: 2 (quadratic decay)

Enhancement adjustments:
- Trend boost coefficient: 0.4
- Volatility dampening: 0.2 (reduce quantity by 20% when volatility high)
- Liquidity protection: Maintain minimum 10% position reserve

Constraints:
- Maximum single order: 20 units (or configurable)
- Minimum remaining position: Position × 0.1

**Position Management:**
- Initial position tracking (default: 100 units)
- Remaining position updates after each trade
- Trade history logging with metadata
- Position ratio calculation for risk checks

#### 5. Risk Management System

**Pre-Trade Risk Controls:**

Multi-layer checking mechanism (chain of responsibility pattern):

1. **Volatility Risk Checker**
   - Warning threshold: 10% intraday volatility
   - Red-line threshold: 15% intraday volatility
   - Action: Reduce quantity by 50% at warning, block at red-line
   - Risk level: 2 (warning), 3 (red-line)

2. **Liquidity Risk Checker**
   - Threshold: Market depth < 70% of normal
   - Action: Reduce quantity by 40%
   - Risk level: 1

3. **Concentration Risk Checker** (for buying scenarios)
   - Limit: Maximum 30% position concentration
   - Action: Cap new position additions to maintain limit
   - Risk level: 1-2 based on severity

4. **Compliance Checker**
   - Trading hours validation
   - Single trade limit: 200 units maximum
   - Action: Adjust quantity or block trade
   - Risk level: 2-3 based on violation type

**Risk Response:**
- Approved: Pass to execution with possible quantity adjustment
- Rejected: Block trade with detailed reason
- Risk level scoring: 0 (no risk) to 3 (critical)

**Post-Trade Audit:**
- Market impact assessment
- Risk state snapshot (volatility, liquidity, concentration)
- Trade execution quality metrics
- Compliance verification

#### 6. Market Signal Integration

**Unified Signal Model:**

Standardized signal structure across all components:
- Direction: 1 (bullish), -1 (bearish), 0 (neutral)
- Trend strength: -1.0 to 1.0 (continuous scale)
- Volatility: 0.0 to 1.0 (normalized)
- Time pressure: 0.0 to 1.0 (session progress)
- Signal strength: 0.0 to 1.0 (composite indicator)
- Confidence: 0.0 to 1.0 (reliability estimate)
- Anomalies: List of detected anomalies with severity
- Metadata: Extensible dictionary for additional context

**Signal Synthesis:**

Multi-factor weighted aggregation:
- Technical weight: 0.35
- Sentiment weight: 0.40
- Volatility weight: 0.15
- Time pressure weight: -0.10 (negative correlation)

Confidence calculation considers:
- Trend consistency (40%)
- Volatility stability (30%)
- Data completeness (30%)

Anomaly override mechanism:
- Severe anomalies (severity > 0.7) trigger conservative strategy
- Sets final score to -1.0 (defensive posture)

#### 7. Simulation and Visualization

**Market Simulator:**
- Price generation with configurable trend modes (upward, downward, fluctuating)
- Realistic noise injection with appropriate statistical properties
- Cyclical component modeling
- Multi-timeframe data generation respecting frequency constraints

**Visualization Components:**
- Real-time price chart with trend line overlay
- Trading volume adjustment display
- Dual-panel layout for price and strategy metrics
- Color-coded console output for different signal types
- Animation support for time-series evolution

**Performance Metrics:**
- Execution price tracking
- Slippage estimation
- Position turnover rate
- Average holding period per trade batch

## Non-Functional Requirements

### Performance

**Latency Requirements:**
- Data processing latency: < 100ms per update cycle
- Strategy decision latency: < 50ms
- Risk check latency: < 20ms per checker
- Total system latency: < 200ms end-to-end

**Throughput:**
- Support 500+ data points per second across all instruments
- Handle burst data with buffering (up to 1000 points)

**Memory Management:**
- Bounded historical data storage (default: 390 minutes for HSI)
- Automatic old data eviction using deque structures
- Maximum memory footprint: 500MB for core system

### Reliability

**Data Quality:**
- Graceful degradation when data insufficient (return neutral signals)
- Fallback mechanisms for missing features
- Validation of all input data with clear error messages

**Error Handling:**
- Comprehensive exception catching at all module boundaries
- Logging of all errors with context information
- Recovery strategies for transient failures

**System Stability:**
- No memory leaks in long-running operations
- Proper resource cleanup (file handles, network connections)
- Thread-safety for concurrent data updates (if applicable)

### Maintainability

**Code Organization:**
- Clear separation of concerns (data, analysis, strategy, risk, execution)
- Modular architecture with well-defined interfaces
- Minimal coupling between components
- Dependency injection for testability

**Configuration Management:**
- Centralized configuration classes
- Environment-specific parameter overrides
- Runtime configuration validation
- Clear documentation of all parameters

**Documentation:**
- Docstrings for all public methods with parameter and return types
- High-level architecture documentation
- Decision rationale for key design choices
- Usage examples for each major component

**Testing:**
- Unit tests for all core algorithms
- Integration tests for data flow
- Scenario-based tests (bull market, bear market, high volatility)
- Edge case coverage (minimal data, anomalies, boundary conditions)
- Test coverage target: > 80%

### Scalability

**Extensibility:**
- Plugin architecture for new strategy types
- Easy addition of new technical indicators
- Configurable risk checker chain
- Support for additional data sources

**Multi-Instrument Support:**
- Generic data model supporting various instruments
- Symbol-based routing for instrument-specific logic
- Centralized instrument metadata registry

## Data Models

### Core Data Structures

#### Market Data
- symbol: Instrument identifier (HSI, HSFI, VHSI, HSCAT100)
- timestamp: ISO format datetime string
- current: Current price (float)
- high: Period high price (optional, float)
- low: Period low price (optional, float)
- turnover: Trading volume/turnover (optional, float)

#### Market Signal
- direction: Trading direction (-1, 0, 1)
- trend_strength: Trend magnitude (-1.0 to 1.0)
- volatility: Normalized volatility (0.0 to 1.0)
- time_pressure: Session progress (0.0 to 1.0)
- strength: Overall signal strength (0.0 to 1.0)
- confidence: Reliability score (0.0 to 1.0)
- price: Reference price (float)
- anomalies: List of anomaly dictionaries
- metadata: Extensible key-value pairs
- timestamp: ISO format datetime

#### Trading Signal/Order
- strategy_type: Strategy identifier (trend_following, time_urgency, mean_reversion, default)
- action: Order action (BUY, SELL, HOLD)
- quantity: Order size (integer units)
- price: Target price or price strategy descriptor
- price_strategy: Pricing approach (aggressive, optimistic, normal, cautious, urgent)
- timestamp: ISO format datetime
- rationale: Human-readable decision explanation
- metadata: Additional order context

#### Risk Assessment
- approved: Boolean approval status
- adjusted_qty: Modified quantity (integer, can be 0)
- reject_reason: Explanation if rejected (string or null)
- risk_level: Severity score (0-3 integer)

#### Configuration Models
- Strategy configuration: Initial units, time windows, thresholds, adjustment factors
- Analyzer configuration: Data windows, weights, prediction horizons, anomaly thresholds
- Risk configuration: Volatility limits, liquidity thresholds, concentration limits, compliance rules

### Data Flow Architecture

```mermaid
graph TB
    A[Market Data Sources] -->|Raw Data| B[Data Preprocessor]
    B -->|Aligned Data| C[Feature Engineer]
    C -->|Features| D[Market Analyzer]
    C -->|Features| E[Predictive Models]
    D -->|Base Signals| F[Signal Synthesizer]
    E -->|Predictions| F
    F -->|Unified Signal| G[Strategy Engine]
    G -->|Order Request| H[Risk Manager]
    H -->|Approved Order| I[Order Executor/Simulator]
    I -->|Execution Result| J[Position Manager]
    J -->|Position Update| G
    H -->|Risk State| K[Audit Logger]
    D -->|Anomaly Alerts| F
```

### Component Interaction Patterns

**Data Processing Pipeline:**
1. Data Preprocessor receives multi-frequency raw data
2. Aligns timestamps to common frequency baseline
3. Handles missing data through interpolation
4. Outputs unified DataFrame with hierarchical columns

**Analysis Flow:**
1. Feature Engineer computes technical, volatility, and cross-market indicators
2. Technical Analyzer generates trend and momentum signals
3. Sentiment Analyzer processes news data
4. Volatility Calculator computes risk metrics
5. Anomaly Detector identifies market irregularities
6. Predictor generates multi-horizon forecasts
7. Synthesizer combines all signals with configurable weights

**Strategy Execution Flow:**
1. Strategy Engine receives unified market signal
2. Identifies dominant strategy type via priority rules
3. Calculates base order quantity
4. Applies strategy-specific enhancements
5. Applies risk adjustments (volatility, liquidity)
6. Generates order with pricing strategy
7. Updates internal position tracking

**Risk Management Flow:**
1. Pre-trade request constructed with order and market context
2. Each risk checker evaluates in sequence
3. First blocking condition stops chain and rejects order
4. Non-blocking conditions accumulate adjustments
5. Final response contains approved quantity and risk level
6. Post-trade audit captures execution metrics

## Technical Architecture

### Module Organization

**Recommended Package Structure:**

```
hangsengindex/
├── core/
│   ├── models.py          # Data models (MarketData, MarketSignal, etc.)
│   └── constants.py       # System-wide constants
├── data/
│   ├── preprocessor.py    # Multi-frequency data alignment
│   ├── features.py        # Feature engineering
│   └── sources.py         # Data source interfaces
├── analysis/
│   ├── technical.py       # Technical indicators
│   ├── sentiment.py       # News sentiment analysis
│   ├── volatility.py      # Volatility calculations
│   ├── anomaly.py         # Anomaly detection
│   ├── predictor.py       # Prediction models
│   └── analyzer.py        # Main analysis orchestrator
├── strategy/
│   ├── base.py            # Base strategy interface
│   ├── trend.py           # Trend following strategy
│   ├── timing.py          # Time urgency strategy
│   ├── reversion.py       # Mean reversion strategy
│   └── engine.py          # Strategy selection and execution
├── risk/
│   ├── checkers.py        # Individual risk checkers
│   ├── engine.py          # Risk evaluation orchestrator
│   └── config.py          # Risk parameters
├── execution/
│   ├── simulator.py       # Market simulator for testing
│   └── position.py        # Position management
├── visualization/
│   ├── charts.py          # Charting components
│   └── console.py         # Console output formatting
└── config/
    ├── base.py            # Base configuration
    └── environments.py    # Environment-specific configs
```

### Technology Recommendations

**Core Dependencies:**
- pandas: Time series data manipulation and alignment
- numpy: Numerical computations and array operations
- dataclasses or pydantic: Type-safe data models with validation
- logging: Structured logging framework

**Analysis Libraries:**
- ta-lib or pandas_ta: Technical indicators
- scikit-learn: Linear regression, feature scaling
- statsmodels: Statistical models (OLS regression)

**Advanced ML (Optional):**
- torch: LSTM neural networks for time series
- prophet: Seasonal decomposition and forecasting

**Testing:**
- unittest or pytest: Unit and integration testing
- unittest.mock: Mocking external dependencies

**Visualization:**
- matplotlib: Chart generation
- colorama: Console color formatting

**Development Tools:**
- type hints (typing module): Static type checking
- black/autopep8: Code formatting
- pylint/flake8: Code quality checks

### Configuration Management

**Hierarchical Configuration:**

Base configuration with sensible defaults:
- System-wide parameters (frequencies, windows, buffer sizes)
- Algorithm parameters (thresholds, weights, decay rates)
- Risk limits (volatility, liquidity, concentration)

Environment-specific overrides:
- Development: Relaxed thresholds, verbose logging
- Testing: Deterministic random seeds, fast execution
- Production: Strict validation, performance optimization

**Configuration Loading:**
- Support for file-based configuration (JSON, YAML, or TOML)
- Environment variable overrides
- Runtime parameter validation with clear error messages
- Immutable configuration objects after initialization

### Error Handling Strategy

**Exception Hierarchy:**
- Base custom exception: TradingSystemError
- Specialized exceptions: DataQualityError, StrategyError, RiskViolationError, ConfigurationError

**Error Recovery:**
- Data errors: Log warning, use fallback values, return neutral signals
- Strategy errors: Log error, default to conservative strategy
- Risk errors: Block trade, log critical alert
- Configuration errors: Fail fast at initialization

**Logging Levels:**
- DEBUG: Detailed parameter values, intermediate calculations
- INFO: Normal operation milestones, trade decisions
- WARNING: Degraded operation, data issues, minor anomalies
- ERROR: Strategy failures, risk violations
- CRITICAL: System-level failures requiring intervention

## Testing Strategy

### Unit Testing Requirements

**Data Processing Tests:**
- Multi-frequency alignment correctness
- Interpolation method validation
- Missing data handling
- Holiday filtering
- Edge cases: empty data, single data point, duplicate timestamps

**Feature Engineering Tests:**
- Technical indicator calculations against known values
- Volatility metric accuracy
- Correlation computation
- Feature completeness validation
- Numerical stability (NaN, infinity handling)

**Analysis Module Tests:**
- Trend detection across different patterns
- Sentiment scoring with various keyword combinations
- Anomaly detection sensitivity
- Prediction model basic sanity checks
- Signal synthesis with different weight configurations

**Strategy Tests:**
- Strategy type identification logic
- Quantity calculation formulas
- Enhancement adjustments
- Risk dampening effects
- Position updates and tracking
- Each strategy type with representative market conditions

**Risk Management Tests:**
- Each risk checker in isolation
- Checker chain behavior
- Blocking vs. non-blocking conditions
- Quantity adjustment calculations
- Compliance rule enforcement
- Post-trade audit data capture

### Integration Testing

**End-to-End Scenarios:**
- Bull market scenario: Continuous upward price movement
- Bear market scenario: Downward trending prices
- High volatility scenario: Large price swings triggering risk controls
- Low liquidity scenario: Reduced trading volume affecting order sizing
- News-driven scenario: Sentiment changes driving strategy shifts
- Time pressure scenario: End-of-session urgency strategy activation
- Anomaly scenario: Price gaps and volatility spikes

**Data Flow Tests:**
- Complete pipeline from raw data to order generation
- Signal propagation through all components
- Configuration changes affecting behavior
- Multi-batch processing with state persistence

### Performance Testing

**Latency Benchmarks:**
- Process 1000 data points and measure end-to-end latency
- Identify bottlenecks through profiling
- Optimize critical paths to meet < 200ms requirement

**Memory Profiling:**
- Long-running simulation (24+ hours simulated time)
- Monitor memory growth and identify leaks
- Verify bounded data structure sizes

**Stress Testing:**
- Burst data arrival (1000 points simultaneously)
- Rapid strategy switches
- Concurrent risk checks

## Migration Strategy

### Phase 1: Core Infrastructure
- Implement unified data models
- Build data preprocessing pipeline
- Create configuration framework
- Establish logging infrastructure
- Set up testing framework

### Phase 2: Analysis Foundation
- Port technical indicator calculations
- Implement volatility metrics
- Build sentiment analyzer
- Create anomaly detector
- Develop basic predictive models

### Phase 3: Strategy Layer
- Implement base strategy interface
- Port each strategy type
- Build strategy selection engine
- Create position manager
- Develop order generation logic

### Phase 4: Risk and Execution
- Implement risk checker chain
- Build risk engine orchestrator
- Create market simulator
- Develop execution interface
- Add post-trade audit

### Phase 5: Advanced Features
- Integrate ML-based predictors (LSTM, Prophet)
- Add visualization components
- Implement performance analytics
- Create monitoring dashboards
- Build backtesting framework

### Phase 6: Optimization and Hardening
- Performance profiling and optimization
- Comprehensive integration testing
- Documentation completion
- Production readiness review
- Deployment automation

## Key Decision Points

### Design Choices Requiring User Input

1. **Architecture Style**
   - Option A: Monolithic single-process application
   - Option B: Microservices with message queue (Kafka/RabbitMQ)
   - Option C: Event-driven architecture with asyncio

2. **Data Storage**
   - Option A: In-memory only (restart loses state)
   - Option B: SQLite for lightweight persistence
   - Option C: TimescaleDB/InfluxDB for time-series optimization
   - Option D: Redis for high-performance caching

3. **ML Model Complexity**
   - Option A: Simple statistical models only (linear regression, moving averages)
   - Option B: Include LSTM and Prophet for advanced predictions
   - Option C: Ensemble approach combining multiple model types

4. **Execution Mode**
   - Option A: Simulation only (paper trading)
   - Option B: Simulation with broker API integration preparation
   - Option C: Full live trading support with failsafes

5. **Real-time vs. Batch**
   - Option A: Pure real-time streaming architecture
   - Option B: Micro-batching (e.g., process every 2 seconds)
   - Option C: Hybrid with both modes supported

6. **Deployment Target**
   - Option A: Standalone desktop application
   - Option B: Cloud-native deployment (AWS/Azure/GCP)
   - Option C: On-premise server deployment
   - Option D: Edge deployment (low-latency requirements)

## Risk and Constraints

### Technical Risks
- Market data feed reliability and latency variations
- Model accuracy degradation in unprecedented market conditions
- System latency exceeding decision window during high volatility
- Memory constraints with extended historical data requirements

### Mitigation Strategies
- Implement data feed redundancy and failover mechanisms
- Continuous model monitoring and retraining procedures
- Performance budgets and circuit breakers for latency spikes
- Configurable data retention policies with automatic pruning

### Known Limitations
- News sentiment analysis limited to predefined keyword lists (no NLP)
- Linear regression as baseline predictor (limited non-linear pattern capture)
- Simulation lacks realistic market microstructure (order book dynamics)
- No multi-asset portfolio optimization (single instrument focus)

### Compliance Considerations
- Trading hour enforcement to prevent unauthorized out-of-hours activity
- Position limit validation to comply with exchange rules
- Audit trail for all trading decisions and risk overrides
- Circuit breakers for extreme market movements

## Glossary

**HSI**: Hang Seng Index - Main stock market index for Hong Kong Stock Exchange
**HSFI**: Hang Seng Index Futures - Derivative contract based on HSI
**VHSI**: Volatility Index - Measure of implied volatility in HSI options
**HSCAT100**: Hang Seng Category 100 - Subset index tracking largest 100 companies

**Trend Strength**: Normalized measure (-1.0 to 1.0) of price momentum direction
**Time Pressure**: Ratio (0.0 to 1.0) of elapsed trading time to total session duration
**Volatility Z-Score**: Standardized volatility measure relative to historical mean
**Futures Premium**: Price difference between futures and spot index

**Strategy Types**:
- Trend Following: Momentum-based approach amplifying positions in trend direction
- Mean Reversion: Counter-trend strategy assuming price returns to average
- Time Urgency: Deadline-driven liquidation strategy
- Default: Baseline gradual position reduction

**Risk Levels**:
- 0: No identified risk
- 1: Minor risk requiring monitoring
- 2: Moderate risk requiring order adjustment
- 3: Critical risk requiring trade blocking

**Price Strategies**:
- Aggressive: Accept higher slippage for faster execution
- Optimistic: Aim for better prices with moderate urgency
- Normal: Standard execution balancing price and timing
- Cautious: Prioritize price over speed
- Urgent: Immediate execution regardless of price impact

## Appendix

### Reference Implementations

**Simple Slope-Based System** (working/HSISlopeAnalyzer.py):
- Linear regression trend detection
- Basic upward/downward/fluctuating classification
- Foundation for more complex strategies

**Multi-Factor Analysis System** (Analyzer.py):
- Comprehensive signal synthesis
- Multiple sub-analyzers with weighted aggregation
- Anomaly detection integration
- Multi-horizon prediction

**Enhanced Strategy System** (Strategy.py):
- Priority-based strategy selection
- Dynamic quantity adjustment
- Risk-aware position management
- Price strategy optimization

**Comprehensive Risk Management** (RiskManager.py):
- Multi-layer risk checking
- Configurable thresholds and responses
- Pre-trade and post-trade workflows
- Compliance enforcement

**Advanced ML System** (codecup.py):
- LSTM neural network predictor
- Prophet seasonal decomposition
- XGBoost anomaly detection
- Q-learning strategy optimization

### Configuration Examples

Minimal configuration for development:
- Initial position: 100 units
- Time window: 600 seconds (10 minutes)
- Base sale ratio: 0.2 (20% per decision)
- Volatility threshold: 10%
- Trend threshold: 0.3 points/second

Production-grade configuration:
- Initial position: 1000 units
- Time window: 23400 seconds (6.5 hours full session)
- Base sale ratio: 0.1 (conservative 10%)
- Volatility threshold: 8%
- Risk red-line: 15%
- Minimum correlation: 0.6
- Single trade limit: 200 units

### Performance Benchmarks

Expected performance targets:
- Data processing: 500 points/second throughput
- Feature calculation: < 50ms for full feature set
- Strategy decision: < 30ms average
- Risk check: < 10ms per checker
- Memory usage: < 300MB steady state
- Historical data: 390 minutes (23400 data points at 2-second frequency)

### Testing Data Scenarios

Bull market test data:
- HSI: 28000 base, +0.8 points/second slope, ±5 points noise
- VHSI: 20 base, low volatility
- HSFI: Positive premium (futures leading spot)
- High correlation with HSCAT100

Bear market test data:
- HSI: 28000 base, -1.2 points/second slope, ±7 points noise
- VHSI: 30 base, elevated volatility
- HSFI: Negative premium (futures lagging spot)
- Diverging correlation patterns

High volatility test data:
- HSI: Wide random walks, ±15 points noise
- VHSI: 40+ (Z-score > 3.0)
- Frequent price gaps > 1.5%
- Volume spikes and liquidity droughts
