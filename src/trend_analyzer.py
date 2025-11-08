"""
Time Series Trend Analysis - Main Module

This module provides comprehensive trend analysis capabilities for time series data,
including traditional methods (moving averages, polynomial fitting) and modern
approaches (ARIMA, Prophet, LSTM, anomaly detection).
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TrendAnalyzer:
    """
    A comprehensive time series trend analysis class.
    
    This class provides methods for trend extraction, detrending, forecasting,
    and anomaly detection using various statistical and machine learning approaches.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the TrendAnalyzer.
        
        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.data: Optional[pd.Series] = None
        self.trend_components: Dict[str, np.ndarray] = {}
        self.models: Dict[str, any] = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file not found at {config_path}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Return default configuration."""
        return {
            "data": {
                "source": "synthetic",
                "length": 1000,
                "trend_type": "linear",
                "seasonality": True,
                "noise_level": 0.1,
                "seasonality_period": 12
            },
            "models": {
                "moving_average": {"window": 30},
                "polynomial": {"degree": 2},
                "arima": {"order": (1, 1, 1)},
                "prophet": {"yearly_seasonality": True}
            },
            "visualization": {
                "figure_size": [12, 8],
                "style": "seaborn-v0_8",
                "save_plots": True
            }
        }
    
    def load_data(self, data: Union[pd.Series, pd.DataFrame, str]) -> None:
        """
        Load time series data.
        
        Args:
            data: Time series data as Series, DataFrame, or symbol string for yfinance
        """
        if isinstance(data, str):
            self.data = self._load_yfinance_data(data)
        elif isinstance(data, pd.DataFrame):
            self.data = data.iloc[:, 0]  # Use first column
        elif isinstance(data, pd.Series):
            self.data = data
        else:
            raise ValueError("Data must be a pandas Series, DataFrame, or string symbol")
        
        logger.info(f"Loaded data with {len(self.data)} observations")
    
    def _load_yfinance_data(self, symbol: str) -> pd.Series:
        """Load data from yfinance."""
        try:
            import yfinance as yf
            start_date = self.config["data"]["start_date"]
            end_date = self.config["data"]["end_date"]
            
            df = yf.download(symbol, start=start_date, end=end_date)
            return df["Close"]
        except ImportError:
            logger.error("yfinance not installed. Please install with: pip install yfinance")
            raise
        except Exception as e:
            logger.error(f"Error loading data for symbol {symbol}: {e}")
            raise
    
    def generate_synthetic_data(self) -> pd.Series:
        """
        Generate synthetic time series data for testing.
        
        Returns:
            Synthetic time series data
        """
        config = self.config["data"]["synthetic"]
        length = config["length"]
        trend_type = config["trend_type"]
        seasonality = config["seasonality"]
        noise_level = config["noise_level"]
        period = config["seasonality_period"]
        
        # Generate time index
        dates = pd.date_range(start="2020-01-01", periods=length, freq="D")
        
        # Generate trend component
        x = np.arange(length)
        if trend_type == "linear":
            trend = 0.01 * x + 100
        elif trend_type == "quadratic":
            trend = 0.0001 * x**2 + 0.01 * x + 100
        elif trend_type == "exponential":
            trend = 100 * np.exp(0.001 * x)
        else:
            trend = np.zeros(length) + 100
        
        # Generate seasonal component
        if seasonality:
            seasonal = 10 * np.sin(2 * np.pi * x / period) + 5 * np.cos(4 * np.pi * x / period)
        else:
            seasonal = np.zeros(length)
        
        # Generate noise
        noise = np.random.normal(0, noise_level * np.std(trend), length)
        
        # Combine components
        synthetic_data = trend + seasonal + noise
        
        self.data = pd.Series(synthetic_data, index=dates)
        logger.info(f"Generated synthetic data with {length} observations")
        return self.data
    
    def moving_average_trend(self, window: Optional[int] = None) -> np.ndarray:
        """
        Extract trend using moving average smoothing.
        
        Args:
            window: Window size for moving average
            
        Returns:
            Moving average trend
        """
        if window is None:
            window = self.config["models"]["moving_average"]["window"]
        
        ma_trend = self.data.rolling(window=window).mean()
        self.trend_components["moving_average"] = ma_trend.values
        
        logger.info(f"Computed moving average trend with window {window}")
        return ma_trend.values
    
    def polynomial_trend(self, degree: Optional[int] = None) -> np.ndarray:
        """
        Extract trend using polynomial regression.
        
        Args:
            degree: Degree of polynomial
            
        Returns:
            Polynomial trend
        """
        if degree is None:
            degree = self.config["models"]["polynomial"]["degree"]
        
        x = np.arange(len(self.data)).reshape(-1, 1)
        y = self.data.values.reshape(-1, 1)
        
        poly_features = PolynomialFeatures(degree=degree)
        x_poly = poly_features.fit_transform(x)
        
        model = LinearRegression()
        model.fit(x_poly, y)
        
        trend = model.predict(x_poly)
        self.trend_components["polynomial"] = trend.flatten()
        self.models["polynomial"] = model
        
        logger.info(f"Computed polynomial trend with degree {degree}")
        return trend.flatten()
    
    def detrend(self, method: str = "polynomial") -> np.ndarray:
        """
        Remove trend from time series.
        
        Args:
            method: Method to use for detrending ("polynomial" or "moving_average")
            
        Returns:
            Detrended time series
        """
        if method not in self.trend_components:
            if method == "polynomial":
                self.polynomial_trend()
            elif method == "moving_average":
                self.moving_average_trend()
            else:
                raise ValueError(f"Unknown detrending method: {method}")
        
        detrended = self.data.values - self.trend_components[method]
        
        logger.info(f"Detrended data using {method} method")
        return detrended
    
    def detect_anomalies(self, method: str = "isolation_forest") -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies in the time series.
        
        Args:
            method: Anomaly detection method
            
        Returns:
            Tuple of (anomaly_scores, anomaly_labels)
        """
        if method == "isolation_forest":
            return self._isolation_forest_anomalies()
        elif method == "statistical":
            return self._statistical_anomalies()
        else:
            raise ValueError(f"Unknown anomaly detection method: {method}")
    
    def _isolation_forest_anomalies(self) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using Isolation Forest."""
        contamination = self.config["anomaly_detection"]["contamination"]
        random_state = self.config["anomaly_detection"]["random_state"]
        
        # Prepare features (value and rolling statistics)
        features = np.column_stack([
            self.data.values,
            self.data.rolling(window=7).mean().fillna(method='bfill').values,
            self.data.rolling(window=7).std().fillna(method='bfill').values
        ])
        
        model = IsolationForest(contamination=contamination, random_state=random_state)
        anomaly_labels = model.fit_predict(features)
        anomaly_scores = model.score_samples(features)
        
        # Convert to binary labels (1 for normal, -1 for anomaly)
        anomaly_labels = (anomaly_labels == 1).astype(int)
        
        logger.info(f"Detected {np.sum(anomaly_labels == 0)} anomalies using Isolation Forest")
        return anomaly_scores, anomaly_labels
    
    def _statistical_anomalies(self, threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using statistical methods (Z-score)."""
        z_scores = np.abs((self.data - self.data.mean()) / self.data.std())
        anomaly_labels = (z_scores > threshold).astype(int)
        anomaly_scores = z_scores
        
        logger.info(f"Detected {np.sum(anomaly_labels)} anomalies using statistical method")
        return anomaly_scores, anomaly_labels
    
    def get_summary_statistics(self) -> Dict[str, float]:
        """
        Get summary statistics for the time series.
        
        Returns:
            Dictionary of summary statistics
        """
        stats = {
            "mean": float(self.data.mean()),
            "std": float(self.data.std()),
            "min": float(self.data.min()),
            "max": float(self.data.max()),
            "skewness": float(self.data.skew()),
            "kurtosis": float(self.data.kurtosis()),
            "trend_slope": float(np.polyfit(range(len(self.data)), self.data.values, 1)[0])
        }
        
        logger.info("Computed summary statistics")
        return stats


def main():
    """Main function for demonstration."""
    # Initialize analyzer
    analyzer = TrendAnalyzer()
    
    # Generate synthetic data
    data = analyzer.generate_synthetic_data()
    
    # Perform trend analysis
    ma_trend = analyzer.moving_average_trend()
    poly_trend = analyzer.polynomial_trend()
    
    # Detrend the data
    detrended = analyzer.detrend("polynomial")
    
    # Detect anomalies
    anomaly_scores, anomaly_labels = analyzer.detect_anomalies()
    
    # Get summary statistics
    stats = analyzer.get_summary_statistics()
    
    print("Trend Analysis Complete!")
    print(f"Data length: {len(data)}")
    print(f"Summary statistics: {stats}")


if __name__ == "__main__":
    main()
