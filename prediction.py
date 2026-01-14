"""
prediction.py: Handles crowd prediction based on historical data.
Uses exponential smoothing and weighted linear regression for better accuracy.
"""
import time
from collections import deque
import numpy as np

class CrowdPredictor:
    def __init__(self, history_window=30, prediction_horizon=600, alpha=0.3):
        """
        Args:
            history_window: Time window in seconds to use for prediction (default: 30 seconds)
            prediction_horizon: Time in seconds to predict ahead (default: 600 = 10 minutes)
            alpha: Exponential smoothing factor (0-1, higher = more weight to recent data)
        """
        self.history_window = history_window
        self.prediction_horizon = prediction_horizon
        self.alpha = alpha
        # Store (timestamp, count) pairs
        self.history = deque(maxlen=1000)  # Store up to 1000 data points
        self.smoothed_value = None  # For exponential smoothing
        
    def add_data_point(self, count):
        """Add a new data point with current timestamp."""
        current_time = time.time()
        self.history.append((current_time, count))
        
        # Update exponential smoothing
        if self.smoothed_value is None:
            self.smoothed_value = float(count)
        else:
            self.smoothed_value = self.alpha * count + (1 - self.alpha) * self.smoothed_value
    
    def get_recent_data(self, window_seconds=None):
        """Get data points within the specified time window."""
        if window_seconds is None:
            window_seconds = self.history_window
        
        current_time = time.time()
        cutoff_time = current_time - window_seconds
        
        recent_data = [(t, c) for t, c in self.history if t >= cutoff_time]
        return recent_data
    
    def predict(self):
        """
        Predict future crowd count using weighted linear regression and exponential smoothing.
        Returns: predicted_count (rounded), trend (increasing/decreasing/stable)
        """
        recent_data = self.get_recent_data()
        
        if len(recent_data) < 2:
            # Not enough data, return smoothed value or current count
            if self.smoothed_value is not None:
                return round(self.smoothed_value), 'stable'
            if len(self.history) > 0:
                current_count = self.history[-1][1]
                return round(current_count), 'stable'
            return 0, 'stable'
        
        # Extract timestamps and counts
        timestamps = np.array([t for t, c in recent_data])
        counts = np.array([c for t, c in recent_data])
        
        # Normalize timestamps to start from 0
        timestamps = timestamps - timestamps[0]
        
        if len(timestamps) > 1 and timestamps[-1] != timestamps[0]:
            # Weighted linear regression (more weight to recent data)
            # Use exponential weights: w = exp(-decay * (max_time - time))
            max_time = timestamps[-1]
            decay = 0.1  # Decay factor for weights
            weights = np.exp(-decay * (max_time - timestamps))
            weights = weights / np.sum(weights)  # Normalize weights
            
            # Weighted least squares
            n = len(timestamps)
            sum_w = np.sum(weights)
            sum_wx = np.sum(weights * timestamps)
            sum_wy = np.sum(weights * counts)
            sum_wxy = np.sum(weights * timestamps * counts)
            sum_wx2 = np.sum(weights * timestamps ** 2)
            
            denominator = sum_w * sum_wx2 - sum_wx ** 2
            if abs(denominator) > 1e-10:  # Avoid division by zero
                slope = (sum_w * sum_wxy - sum_wx * sum_wy) / denominator
                intercept = (sum_wy - slope * sum_wx) / sum_w
                
                # Predict at future time point
                future_time = timestamps[-1] + self.prediction_horizon
                linear_prediction = slope * future_time + intercept
                
                # Combine with exponential smoothing for stability
                if self.smoothed_value is not None:
                    # Blend linear prediction with smoothed value (70% linear, 30% smoothed)
                    predicted_count = 0.7 * linear_prediction + 0.3 * self.smoothed_value
                else:
                    predicted_count = linear_prediction
                
                # Apply constraints: non-negative and reasonable bounds
                predicted_count = max(0, predicted_count)
                # Cap prediction at 3x current smoothed value to avoid unrealistic spikes
                if self.smoothed_value is not None:
                    predicted_count = min(predicted_count, self.smoothed_value * 3)
                
                # Determine trend with better thresholds
                # Use relative slope (slope relative to current value)
                current_avg = np.mean(counts[-5:]) if len(counts) >= 5 else np.mean(counts)
                relative_slope = slope / max(current_avg, 1)  # Normalize by current value
                
                if relative_slope > 0.05:  # 5% increase per second threshold
                    trend = 'increasing'
                elif relative_slope < -0.05:  # 5% decrease per second threshold
                    trend = 'decreasing'
                else:
                    trend = 'stable'
                
                return round(predicted_count), trend
            else:
                # Fallback: use exponential smoothing
                if self.smoothed_value is not None:
                    return round(self.smoothed_value), 'stable'
                avg_count = np.mean(counts)
                return round(avg_count), 'stable'
        else:
            # Fallback: return smoothed value or most recent
            if self.smoothed_value is not None:
                return round(self.smoothed_value), 'stable'
            current_count = recent_data[-1][1]
            return round(current_count), 'stable'
    
    def get_prediction_info(self):
        """Get prediction with additional metadata."""
        predicted_count, trend = self.predict()
        recent_data = self.get_recent_data()
        
        current_count = recent_data[-1][1] if recent_data else 0
        
        return {
            'predicted_count': predicted_count,
            'current_count': current_count,
            'trend': trend,
            'prediction_horizon_minutes': self.prediction_horizon / 60,
            'history_points': len(recent_data)
        }
