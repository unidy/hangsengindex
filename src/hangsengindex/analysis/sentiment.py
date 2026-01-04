"""
Sentiment analysis module for news and market sentiment.
"""

from datetime import datetime
from typing import List, Dict
import numpy as np
import logging
import sys
sys.path.append('d:\\git\\CodeCup\\HangSengIndex\\src')

from hangsengindex.core.models import NewsItem

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    News sentiment analyzer with temporal decay.
    
    Analyzes news content using keyword matching and applies
    time-based decay to older news items.
    """
    
    def __init__(self, decay_rate: float = 0.95):
        """
        Initialize sentiment analyzer.
        
        Args:
            decay_rate: Hourly decay rate for sentiment (0.95 = 5% decay per hour)
        """
        self.decay_rate = decay_rate
        self.keyword_weights = self._initialize_keywords()
    
    def _initialize_keywords(self) -> Dict[str, Dict[str, float]]:
        """Initialize keyword weights for sentiment analysis."""
        return {
            'positive': {
                '暴涨': 0.9,
                '利好': 0.8,
                '突破': 0.7,
                '买入': 0.85,
                '上涨': 0.6,
                '看涨': 0.7,
                '增长': 0.5
            },
            'negative': {
                '暴跌': -1.0,
                '利空': -0.9,
                '破位': -0.8,
                '卖出': -0.9,
                '战争': -1.0,
                '关税': -0.9,
                'Trump': -0.8,
                '下跌': -0.6,
                '看跌': -0.7
            }
        }
    
    def analyze(self, news_items: List[NewsItem]) -> Dict:
        """
        Analyze news sentiment with temporal decay.
        
        Args:
            news_items: List of NewsItem objects
            
        Returns:
            Dictionary with sentiment analysis:
                - score: Aggregated sentiment score (-1.0 to 1.0)
                - item_count: Number of news items processed
                - positive_count: Count of positive sentiment items
                - negative_count: Count of negative sentiment items
        """
        if not news_items:
            return self._empty_result()
        
        total_score = 0.0
        positive_count = 0
        negative_count = 0
        now = datetime.now()
        
        for item in news_items:
            try:
                # Calculate time decay
                news_time = datetime.fromisoformat(item.timestamp)
                hours_diff = (now - news_time).total_seconds() / 3600
                decay = self.decay_rate ** hours_diff
                
                # Calculate item sentiment
                item_score = self._score_content(item.content)
                
                # Apply decay and accumulate
                total_score += item_score * decay
                
                if item_score > 0:
                    positive_count += 1
                elif item_score < 0:
                    negative_count += 1
                
            except Exception as e:
                logger.warning(f"Error processing news item: {e}")
                continue
        
        # Normalize using tanh to bound in [-1, 1]
        normalized_score = np.tanh(total_score / 3.0)
        
        return {
            'score': float(normalized_score),
            'item_count': len(news_items),
            'positive_count': positive_count,
            'negative_count': negative_count,
            'raw_score': total_score
        }
    
    def _score_content(self, content: str) -> float:
        """
        Score individual news content using keyword matching.
        
        Args:
            content: News content text
            
        Returns:
            Sentiment score for the content
        """
        score = 0.0
        content_lower = content.lower()
        
        # Check positive keywords
        for keyword, weight in self.keyword_weights['positive'].items():
            if keyword.lower() in content_lower or keyword in content:
                score += weight
        
        # Check negative keywords
        for keyword, weight in self.keyword_weights['negative'].items():
            if keyword.lower() in content_lower or keyword in content:
                score += weight  # Already negative
        
        return score
    
    def _empty_result(self) -> Dict:
        """Return empty result when no news items."""
        return {
            'score': 0.0,
            'item_count': 0,
            'positive_count': 0,
            'negative_count': 0,
            'raw_score': 0.0
        }
    
    def add_keyword(self, keyword: str, weight: float, sentiment_type: str = 'positive'):
        """
        Add custom keyword for sentiment analysis.
        
        Args:
            keyword: Keyword to add
            weight: Weight (positive for bullish, negative for bearish)
            sentiment_type: 'positive' or 'negative'
        """
        if sentiment_type not in self.keyword_weights:
            raise ValueError(f"Invalid sentiment_type: {sentiment_type}")
        
        self.keyword_weights[sentiment_type][keyword] = weight
