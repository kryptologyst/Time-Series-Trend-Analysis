#!/usr/bin/env python3
"""
Main entry point for Time Series Trend Analysis project.

This module provides both CLI and programmatic interfaces for comprehensive
time series trend analysis, forecasting, and anomaly detection.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml
from src.trend_analyzer import TrendAnalyzer
from src.visualizer import TimeSeriesVisualizer
from src.forecaster import TimeSeriesForecaster

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TimeSeriesAnalysisPipeline:
    """
    Complete pipeline for time series trend analysis.
    
    This class orchestrates the entire analysis workflow including
    data loading, trend analysis, anomaly detection, forecasting,
    and visualization.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the analysis pipeline.
        
        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.analyzer = TrendAnalyzer(config_path)
        self.visualizer = TimeSeriesVisualizer(self.config.get("visualization", {}))
        self.forecaster = TimeSeriesForecaster(self.config)
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent / "config" / "config.yaml"
        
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
                "synthetic": {
                    "length": 1000,
                    "trend_type": "linear",
                    "seasonality": True,
                    "noise_level": 0.1,
                    "seasonality_period": 12
                }
            },
            "models": {
                "moving_average": {"window": 30},
                "polynomial": {"degree": 2},
                "arima": {"order": (1, 1, 1)},
                "prophet": {"yearly_seasonality": True}
            },
            "visualization": {
                "figure_size": [12, 8],
                "save_plots": True
            }
        }
    
    def run_complete_analysis(self, output_dir: Optional[str] = None) -> Dict:
        """
        Run complete time series analysis pipeline.
        
        Args:
            output_dir: Directory to save results and plots
            
        Returns:
            Dictionary containing analysis results
        """
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("Starting complete time series analysis pipeline")
        
        # Load or generate data
        if self.config["data"]["source"] == "synthetic":
            data = self.analyzer.generate_synthetic_data()
            logger.info(f"Generated synthetic data with {len(data)} observations")
        else:
            # Load external data
            data = self._load_external_data()
            logger.info(f"Loaded external data with {len(data)} observations")
        
        # Perform trend analysis
        logger.info("Performing trend analysis")
        ma_trend = self.analyzer.moving_average_trend()
        poly_trend = self.analyzer.polynomial_trend()
        
        # Detrend the data
        detrended = self.analyzer.detrend("polynomial")
        
        # Detect anomalies
        logger.info("Detecting anomalies")
        anomaly_scores, anomaly_labels = self.analyzer.detect_anomalies()
        
        # Generate forecasts
        logger.info("Generating forecasts")
        forecasts = self._generate_forecasts(data)
        
        # Create visualizations
        logger.info("Creating visualizations")
        self._create_visualizations(
            data, 
            self.analyzer.trend_components, 
            detrended,
            anomaly_scores, 
            anomaly_labels,
            forecasts,
            output_dir
        )
        
        # Compile results
        results = {
            "data_summary": self.analyzer.get_summary_statistics(),
            "trend_components": self.analyzer.trend_components,
            "anomaly_summary": {
                "total_points": len(data),
                "anomalies": int(np.sum(anomaly_labels == 0)),
                "normal_points": int(np.sum(anomaly_labels == 1)),
                "anomaly_rate": float(np.mean(anomaly_labels == 0))
            },
            "forecasts": forecasts,
            "forecast_metrics": self.forecaster.metrics
        }
        
        # Save results
        if output_dir:
            self._save_results(results, output_dir)
        
        logger.info("Analysis pipeline completed successfully")
        return results
    
    def _load_external_data(self) -> pd.Series:
        """Load external data based on configuration."""
        data_config = self.config["data"]
        
        if data_config["source"] == "yfinance":
            symbol = data_config["symbol"]
            start_date = data_config["start_date"]
            end_date = data_config["end_date"]
            
            try:
                import yfinance as yf
                df = yf.download(symbol, start=start_date, end=end_date)
                return df["Close"]
            except ImportError:
                logger.error("yfinance not available. Install with: pip install yfinance")
                raise
        
        elif data_config["source"] == "file":
            file_path = data_config.get("file_path")
            if not file_path:
                raise ValueError("File path not specified in configuration")
            
            df = pd.read_csv(file_path)
            return df.iloc[:, 0]  # Use first column
        
        else:
            raise ValueError(f"Unknown data source: {data_config['source']}")
    
    def _generate_forecasts(self, data: pd.Series) -> Dict[str, np.ndarray]:
        """Generate forecasts using multiple methods."""
        forecasts = {}
        forecast_horizon = self.config.get("forecast_horizon", 30)
        
        # Split data for evaluation
        split_point = int(len(data) * 0.8)
        train_data = data[:split_point]
        
        # ARIMA forecast
        try:
            forecasts["ARIMA"] = self.forecaster.arima_forecast(train_data, forecast_horizon)
        except Exception as e:
            logger.warning(f"ARIMA forecasting failed: {e}")
        
        # Prophet forecast
        try:
            forecasts["Prophet"] = self.forecaster.prophet_forecast(train_data, forecast_horizon)
        except Exception as e:
            logger.warning(f"Prophet forecasting failed: {e}")
        
        # Linear regression forecast
        try:
            forecasts["Linear Regression"] = self.forecaster.linear_regression_forecast(
                train_data, forecast_horizon
            )
        except Exception as e:
            logger.warning(f"Linear regression forecasting failed: {e}")
        
        # LSTM forecast (optional, can be slow)
        if self.config.get("enable_lstm", False):
            try:
                forecasts["LSTM"] = self.forecaster.lstm_forecast(train_data, forecast_horizon)
            except Exception as e:
                logger.warning(f"LSTM forecasting failed: {e}")
        
        return forecasts
    
    def _create_visualizations(
        self,
        data: pd.Series,
        trends: Dict[str, np.ndarray],
        detrended: np.ndarray,
        anomaly_scores: np.ndarray,
        anomaly_labels: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        output_dir: Optional[str]
    ) -> None:
        """Create and save visualizations."""
        save_path = output_dir if output_dir else None
        
        # Trend analysis plots
        if trends:
            self.visualizer.plot_original_vs_trends(
                data, trends, 
                title="Original Data vs Trend Components",
                save_path=f"{save_path}/trend_analysis.png" if save_path else None
            )
            
            self.visualizer.plot_detrended_analysis(
                data, detrended, trends.get("polynomial", np.zeros(len(data))),
                title="Detrending Analysis",
                save_path=f"{save_path}/detrending_analysis.png" if save_path else None
            )
        
        # Anomaly detection plot
        self.visualizer.plot_anomaly_detection(
            data, anomaly_scores, anomaly_labels,
            title="Anomaly Detection Results",
            save_path=f"{save_path}/anomaly_detection.png" if save_path else None
        )
        
        # Forecast comparison plot
        if forecasts:
            self.visualizer.plot_forecast_comparison(
                data, forecasts,
                title="Forecast Comparison",
                save_path=f"{save_path}/forecast_comparison.png" if save_path else None
            )
        
        # Comprehensive dashboard
        self.visualizer.create_dashboard(
            data, trends, detrended, anomaly_scores, anomaly_labels,
            save_path=f"{save_path}/dashboard.png" if save_path else None
        )
    
    def _save_results(self, results: Dict, output_dir: str) -> None:
        """Save analysis results to files."""
        output_path = Path(output_dir)
        
        # Save summary statistics
        stats_df = pd.DataFrame([results["data_summary"]])
        stats_df.to_csv(output_path / "summary_statistics.csv", index=False)
        
        # Save anomaly summary
        anomaly_df = pd.DataFrame([results["anomaly_summary"]])
        anomaly_df.to_csv(output_path / "anomaly_summary.csv", index=False)
        
        # Save forecasts
        if results["forecasts"]:
            forecast_df = pd.DataFrame(results["forecasts"])
            forecast_df.to_csv(output_path / "forecasts.csv")
        
        # Save forecast metrics
        if results["forecast_metrics"]:
            metrics_df = pd.DataFrame(results["forecast_metrics"]).T
            metrics_df.to_csv(output_path / "forecast_metrics.csv")
        
        logger.info(f"Results saved to {output_dir}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Time Series Trend Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default synthetic data
  python main.py
  
  # Run with custom configuration
  python main.py --config config/custom_config.yaml
  
  # Run and save results
  python main.py --output results/
  
  # Run with specific data source
  python main.py --data-source yfinance --symbol AAPL --start-date 2020-01-01
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration YAML file"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for results and plots"
    )
    
    parser.add_argument(
        "--data-source",
        choices=["synthetic", "yfinance", "file"],
        default="synthetic",
        help="Data source for analysis"
    )
    
    parser.add_argument(
        "--symbol",
        type=str,
        help="Stock symbol for yfinance data source"
    )
    
    parser.add_argument(
        "--start-date",
        type=str,
        help="Start date for yfinance data (YYYY-MM-DD)"
    )
    
    parser.add_argument(
        "--end-date",
        type=str,
        help="End date for yfinance data (YYYY-MM-DD)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize pipeline
        pipeline = TimeSeriesAnalysisPipeline(args.config)
        
        # Override configuration with CLI arguments
        if args.data_source:
            pipeline.config["data"]["source"] = args.data_source
        
        if args.symbol:
            pipeline.config["data"]["symbol"] = args.symbol
        
        if args.start_date:
            pipeline.config["data"]["start_date"] = args.start_date
        
        if args.end_date:
            pipeline.config["data"]["end_date"] = args.end_date
        
        # Run analysis
        results = pipeline.run_complete_analysis(args.output)
        
        # Print summary
        print("\n" + "="*60)
        print("TIME SERIES ANALYSIS COMPLETED")
        print("="*60)
        
        print(f"\nData Summary:")
        for key, value in results["data_summary"].items():
            print(f"  {key}: {value:.4f}")
        
        print(f"\nAnomaly Detection:")
        for key, value in results["anomaly_summary"].items():
            print(f"  {key}: {value}")
        
        if results["forecast_metrics"]:
            print(f"\nForecast Metrics:")
            for method, metrics in results["forecast_metrics"].items():
                print(f"  {method}:")
                for metric, value in metrics.items():
                    print(f"    {metric}: {value:.4f}")
        
        if args.output:
            print(f"\nResults saved to: {args.output}")
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
