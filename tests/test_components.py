"""
Unit tests for Time Series Trend Analysis project.

This module contains comprehensive tests for all components including
trend analysis, forecasting, anomaly detection, and visualization.
"""

import unittest
from unittest.mock import patch, MagicMock
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path

# Import modules to test
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from trend_analyzer import TrendAnalyzer
from visualizer import TimeSeriesVisualizer
from forecaster import TimeSeriesForecaster


class TestTrendAnalyzer(unittest.TestCase):
    """Test cases for TrendAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = TrendAnalyzer()
        
        # Create synthetic test data
        np.random.seed(42)
        dates = pd.date_range(start="2020-01-01", periods=100, freq="D")
        trend = np.linspace(100, 200, 100)
        seasonal = 10 * np.sin(2 * np.pi * np.arange(100) / 12)
        noise = np.random.normal(0, 5, 100)
        self.test_data = pd.Series(trend + seasonal + noise, index=dates)
        
    def test_initialization(self):
        """Test TrendAnalyzer initialization."""
        self.assertIsNotNone(self.analyzer.config)
        self.assertIsNone(self.analyzer.data)
        self.assertEqual(len(self.analyzer.trend_components), 0)
        
    def test_load_data_series(self):
        """Test loading pandas Series data."""
        self.analyzer.load_data(self.test_data)
        self.assertIsNotNone(self.analyzer.data)
        self.assertEqual(len(self.analyzer.data), 100)
        
    def test_load_data_dataframe(self):
        """Test loading pandas DataFrame data."""
        df = pd.DataFrame({'value': self.test_data})
        self.analyzer.load_data(df)
        self.assertIsNotNone(self.analyzer.data)
        self.assertEqual(len(self.analyzer.data), 100)
        
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        data = self.analyzer.generate_synthetic_data()
        self.assertIsInstance(data, pd.Series)
        self.assertEqual(len(data), self.analyzer.config["data"]["synthetic"]["length"])
        self.assertIsNotNone(self.analyzer.data)
        
    def test_moving_average_trend(self):
        """Test moving average trend extraction."""
        self.analyzer.load_data(self.test_data)
        ma_trend = self.analyzer.moving_average_trend(window=10)
        
        self.assertIsInstance(ma_trend, np.ndarray)
        self.assertEqual(len(ma_trend), len(self.test_data))
        self.assertIn("moving_average", self.analyzer.trend_components)
        
    def test_polynomial_trend(self):
        """Test polynomial trend extraction."""
        self.analyzer.load_data(self.test_data)
        poly_trend = self.analyzer.polynomial_trend(degree=2)
        
        self.assertIsInstance(poly_trend, np.ndarray)
        self.assertEqual(len(poly_trend), len(self.test_data))
        self.assertIn("polynomial", self.analyzer.trend_components)
        
    def test_detrend(self):
        """Test detrending functionality."""
        self.analyzer.load_data(self.test_data)
        self.analyzer.polynomial_trend(degree=2)
        detrended = self.analyzer.detrend("polynomial")
        
        self.assertIsInstance(detrended, np.ndarray)
        self.assertEqual(len(detrended), len(self.test_data))
        
    def test_detect_anomalies_isolation_forest(self):
        """Test anomaly detection using Isolation Forest."""
        self.analyzer.load_data(self.test_data)
        anomaly_scores, anomaly_labels = self.analyzer.detect_anomalies("isolation_forest")
        
        self.assertIsInstance(anomaly_scores, np.ndarray)
        self.assertIsInstance(anomaly_labels, np.ndarray)
        self.assertEqual(len(anomaly_scores), len(self.test_data))
        self.assertEqual(len(anomaly_labels), len(self.test_data))
        
    def test_detect_anomalies_statistical(self):
        """Test anomaly detection using statistical method."""
        self.analyzer.load_data(self.test_data)
        anomaly_scores, anomaly_labels = self.analyzer.detect_anomalies("statistical")
        
        # Convert to numpy array if it's a pandas Series
        if hasattr(anomaly_scores, 'values'):
            anomaly_scores = anomaly_scores.values
        if hasattr(anomaly_labels, 'values'):
            anomaly_labels = anomaly_labels.values
        
        self.assertIsInstance(anomaly_scores, np.ndarray)
        self.assertIsInstance(anomaly_labels, np.ndarray)
        self.assertEqual(len(anomaly_scores), len(self.test_data))
        self.assertEqual(len(anomaly_labels), len(self.test_data))
        
    def test_get_summary_statistics(self):
        """Test summary statistics calculation."""
        self.analyzer.load_data(self.test_data)
        stats = self.analyzer.get_summary_statistics()
        
        self.assertIsInstance(stats, dict)
        required_keys = ['mean', 'std', 'min', 'max', 'skewness', 'kurtosis', 'trend_slope']
        for key in required_keys:
            self.assertIn(key, stats)
            self.assertIsInstance(stats[key], (int, float))


class TestTimeSeriesVisualizer(unittest.TestCase):
    """Test cases for TimeSeriesVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.visualizer = TimeSeriesVisualizer()
        
        # Create test data
        np.random.seed(42)
        dates = pd.date_range(start="2020-01-01", periods=100, freq="D")
        self.test_data = pd.Series(np.random.randn(100).cumsum() + 100, index=dates)
        
        # Create test trends
        self.test_trends = {
            'moving_average': np.linspace(100, 200, 100),
            'polynomial': np.linspace(95, 205, 100)
        }
        
    def test_initialization(self):
        """Test TimeSeriesVisualizer initialization."""
        self.assertIsNotNone(self.visualizer.config)
        
    def test_plot_original_vs_trends(self):
        """Test plotting original data vs trends."""
        # This test mainly checks that the method doesn't raise exceptions
        try:
            self.visualizer.plot_original_vs_trends(
                self.test_data, 
                self.test_trends,
                title="Test Plot"
            )
        except Exception as e:
            self.fail(f"plot_original_vs_trends raised an exception: {e}")
            
    def test_plot_detrended_analysis(self):
        """Test plotting detrended analysis."""
        detrended = self.test_data.values - self.test_trends['polynomial']
        
        try:
            self.visualizer.plot_detrended_analysis(
                self.test_data,
                detrended,
                self.test_trends['polynomial'],
                title="Test Detrending"
            )
        except Exception as e:
            self.fail(f"plot_detrended_analysis raised an exception: {e}")
            
    def test_plot_anomaly_detection(self):
        """Test plotting anomaly detection results."""
        anomaly_scores = np.random.randn(100)
        anomaly_labels = np.random.randint(0, 2, 100)
        
        try:
            self.visualizer.plot_anomaly_detection(
                self.test_data,
                anomaly_scores,
                anomaly_labels,
                title="Test Anomaly Detection"
            )
        except Exception as e:
            self.fail(f"plot_anomaly_detection raised an exception: {e}")
            
    def test_plot_forecast_comparison(self):
        """Test plotting forecast comparison."""
        forecasts = {
            'ARIMA': np.linspace(200, 250, 30),
            'Prophet': np.linspace(195, 255, 30)
        }
        
        try:
            self.visualizer.plot_forecast_comparison(
                self.test_data,
                forecasts,
                forecast_horizon=30,
                title="Test Forecast Comparison"
            )
        except Exception as e:
            self.fail(f"plot_forecast_comparison raised an exception: {e}")


class TestTimeSeriesForecaster(unittest.TestCase):
    """Test cases for TimeSeriesForecaster class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.forecaster = TimeSeriesForecaster()
        
        # Create test data
        np.random.seed(42)
        dates = pd.date_range(start="2020-01-01", periods=200, freq="D")
        trend = np.linspace(100, 200, 200)
        seasonal = 10 * np.sin(2 * np.pi * np.arange(200) / 12)
        noise = np.random.normal(0, 5, 200)
        self.test_data = pd.Series(trend + seasonal + noise, index=dates)
        
    def test_initialization(self):
        """Test TimeSeriesForecaster initialization."""
        self.assertIsNotNone(self.forecaster.config)
        self.assertEqual(len(self.forecaster.models), 0)
        self.assertEqual(len(self.forecaster.forecasts), 0)
        
    @patch('statsmodels.tsa.arima.model.ARIMA')
    def test_arima_forecast(self, mock_arima):
        """Test ARIMA forecasting."""
        # Mock ARIMA model
        mock_model = MagicMock()
        mock_fitted_model = MagicMock()
        mock_forecast = MagicMock()
        mock_forecast.values = np.array([200, 201, 202, 203, 204])
        
        mock_model.fit.return_value = mock_fitted_model
        mock_fitted_model.forecast.return_value = mock_forecast
        mock_arima.return_value = mock_model
        
        forecast = self.forecaster.arima_forecast(self.test_data, forecast_horizon=5)
        
        self.assertIsInstance(forecast, np.ndarray)
        self.assertEqual(len(forecast), 5)
        self.assertIn("arima", self.forecaster.models)
        self.assertIn("arima", self.forecaster.forecasts)
        
    def test_linear_regression_forecast(self):
        """Test linear regression forecasting."""
        forecast = self.forecaster.linear_regression_forecast(
            self.test_data, 
            forecast_horizon=10
        )
        
        self.assertIsInstance(forecast, np.ndarray)
        self.assertEqual(len(forecast), 10)
        self.assertIn("linear_regression", self.forecaster.models)
        self.assertIn("linear_regression", self.forecaster.forecasts)
        
    def test_evaluate_forecasts(self):
        """Test forecast evaluation."""
        actual = np.array([100, 101, 102, 103, 104])
        forecasts = {
            'method1': np.array([99, 100, 101, 102, 103]),
            'method2': np.array([101, 102, 103, 104, 105])
        }
        
        metrics = self.forecaster.evaluate_forecasts(actual, forecasts)
        
        self.assertIsInstance(metrics, dict)
        self.assertIn('method1', metrics)
        self.assertIn('method2', metrics)
        
        for method in metrics:
            required_metrics = ['MAE', 'MSE', 'RMSE', 'MAPE']
            for metric in required_metrics:
                self.assertIn(metric, metrics[method])
                self.assertIsInstance(metrics[method][metric], (int, float))
                
    def test_ensemble_forecast(self):
        """Test ensemble forecasting."""
        forecasts = {
            'method1': np.array([100, 101, 102]),
            'method2': np.array([102, 103, 104])
        }
        
        ensemble = self.forecaster.ensemble_forecast(forecasts)
        
        self.assertIsInstance(ensemble, np.ndarray)
        self.assertEqual(len(ensemble), 3)
        self.assertIn("ensemble", self.forecaster.forecasts)
        
        # Check that ensemble is reasonable
        expected = np.array([101, 102, 103])  # Average of the two methods
        np.testing.assert_array_almost_equal(ensemble, expected, decimal=5)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = TrendAnalyzer()
        self.visualizer = TimeSeriesVisualizer()
        self.forecaster = TimeSeriesForecaster()
        
    def test_complete_pipeline(self):
        """Test complete analysis pipeline."""
        # Generate synthetic data
        data = self.analyzer.generate_synthetic_data()
        
        # Perform trend analysis
        ma_trend = self.analyzer.moving_average_trend()
        poly_trend = self.analyzer.polynomial_trend()
        
        # Detrend data
        detrended = self.analyzer.detrend("polynomial")
        
        # Detect anomalies
        anomaly_scores, anomaly_labels = self.analyzer.detect_anomalies()
        
        # Generate forecasts
        forecast = self.forecaster.linear_regression_forecast(data, forecast_horizon=30)
        
        # Verify all components work together
        self.assertIsNotNone(data)
        self.assertIsNotNone(ma_trend)
        self.assertIsNotNone(poly_trend)
        self.assertIsNotNone(detrended)
        self.assertIsNotNone(anomaly_scores)
        self.assertIsNotNone(anomaly_labels)
        self.assertIsNotNone(forecast)
        
        # Verify data consistency
        self.assertEqual(len(data), len(ma_trend))
        self.assertEqual(len(data), len(poly_trend))
        self.assertEqual(len(data), len(detrended))
        self.assertEqual(len(data), len(anomaly_scores))
        self.assertEqual(len(data), len(anomaly_labels))
        self.assertEqual(len(forecast), 30)


class TestConfiguration(unittest.TestCase):
    """Test configuration handling."""
    
    def test_config_loading(self):
        """Test configuration loading."""
        analyzer = TrendAnalyzer()
        self.assertIsNotNone(analyzer.config)
        self.assertIn("data", analyzer.config)
        self.assertIn("models", analyzer.config)
        
    def test_config_override(self):
        """Test configuration override."""
        custom_config = {
            "data": {
                "source": "synthetic",
                "synthetic": {"length": 500}
            }
        }
        
        analyzer = TrendAnalyzer()
        analyzer.config.update(custom_config)
        
        self.assertEqual(analyzer.config["data"]["synthetic"]["length"], 500)


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestTrendAnalyzer,
        TestTimeSeriesVisualizer,
        TestTimeSeriesForecaster,
        TestIntegration,
        TestConfiguration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    if not success:
        exit(1)
