"""
Visualization module for time series trend analysis.

This module provides comprehensive plotting capabilities for visualizing
trends, seasonality, anomalies, and forecasting results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.dates import DateFormatter

logger = logging.getLogger(__name__)


class TimeSeriesVisualizer:
    """
    A comprehensive visualization class for time series analysis.
    
    This class provides methods for creating various plots including
    trend analysis, anomaly detection, forecasting, and comparative analysis.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the TimeSeriesVisualizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self._setup_style()
        
    def _setup_style(self) -> None:
        """Setup matplotlib and seaborn styles."""
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Set default figure parameters
        plt.rcParams['figure.figsize'] = self.config.get("figure_size", [12, 8])
        plt.rcParams['figure.dpi'] = self.config.get("dpi", 100)
        plt.rcParams['savefig.dpi'] = self.config.get("dpi", 300)
        
    def plot_original_vs_trends(
        self,
        data: pd.Series,
        trends: Dict[str, np.ndarray],
        title: str = "Original Data vs Trend Components",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot original data against multiple trend components.
        
        Args:
            data: Original time series data
            trends: Dictionary of trend components
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.config.get("figure_size", [12, 8]))
        
        # Plot original data
        ax.plot(data.index, data.values, label="Original Data", alpha=0.7, linewidth=1)
        
        # Plot trend components
        colors = ['red', 'green', 'blue', 'orange', 'purple']
        for i, (name, trend) in enumerate(trends.items()):
            color = colors[i % len(colors)]
            ax.plot(data.index, trend, label=f"{name.title()} Trend", 
                   color=color, linewidth=2)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Format x-axis for dates
        if isinstance(data.index, pd.DatetimeIndex):
            ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_detrended_analysis(
        self,
        original: pd.Series,
        detrended: np.ndarray,
        trend: np.ndarray,
        title: str = "Detrending Analysis",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot detrending analysis showing original, trend, and detrended data.
        
        Args:
            original: Original time series data
            detrended: Detrended time series
            trend: Extracted trend component
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(3, 1, figsize=self.config.get("figure_size", [12, 10]))
        
        # Original data
        axes[0].plot(original.index, original.values, label="Original Data", color='blue')
        axes[0].plot(original.index, trend, label="Trend", color='red', linewidth=2)
        axes[0].set_title("Original Data with Trend", fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Trend component
        axes[1].plot(original.index, trend, label="Trend Component", color='red', linewidth=2)
        axes[1].set_title("Extracted Trend", fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Detrended data
        axes[2].plot(original.index, detrended, label="Detrended Data", color='green')
        axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[2].set_title("Detrended Time Series", fontweight='bold')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        # Format x-axis for dates
        if isinstance(original.index, pd.DatetimeIndex):
            for ax in axes:
                ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Detrending plot saved to {save_path}")
        
        plt.show()
    
    def plot_anomaly_detection(
        self,
        data: pd.Series,
        anomaly_scores: np.ndarray,
        anomaly_labels: np.ndarray,
        title: str = "Anomaly Detection Results",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot anomaly detection results.
        
        Args:
            data: Original time series data
            anomaly_scores: Anomaly scores
            anomaly_labels: Binary anomaly labels (0=anomaly, 1=normal)
            title: Plot title
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 1, figsize=self.config.get("figure_size", [12, 10]))
        
        # Plot original data with anomalies highlighted
        normal_mask = anomaly_labels == 1
        anomaly_mask = anomaly_labels == 0
        
        axes[0].plot(data.index[normal_mask], data.values[normal_mask], 
                    'o', color='blue', alpha=0.6, markersize=3, label='Normal')
        axes[0].plot(data.index[anomaly_mask], data.values[anomaly_mask], 
                    'o', color='red', alpha=0.8, markersize=5, label='Anomaly')
        axes[0].set_title("Time Series with Detected Anomalies", fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot anomaly scores
        axes[1].plot(data.index, anomaly_scores, color='purple', alpha=0.7)
        axes[1].set_title("Anomaly Scores", fontweight='bold')
        axes[1].set_xlabel("Date", fontsize=12)
        axes[1].set_ylabel("Anomaly Score", fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        # Format x-axis for dates
        if isinstance(data.index, pd.DatetimeIndex):
            for ax in axes:
                ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Anomaly detection plot saved to {save_path}")
        
        plt.show()
    
    def plot_forecast_comparison(
        self,
        data: pd.Series,
        forecasts: Dict[str, np.ndarray],
        forecast_horizon: int = 30,
        title: str = "Forecast Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot comparison of different forecasting methods.
        
        Args:
            data: Historical time series data
            forecasts: Dictionary of forecast results
            forecast_horizon: Number of forecast periods
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.config.get("figure_size", [12, 8]))
        
        # Plot historical data
        ax.plot(data.index, data.values, label="Historical Data", color='blue', linewidth=2)
        
        # Generate forecast dates
        last_date = data.index[-1]
        if isinstance(last_date, pd.Timestamp):
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=forecast_horizon,
                freq=data.index.freq or 'D'
            )
        else:
            forecast_dates = range(len(data), len(data) + forecast_horizon)
        
        # Plot forecasts
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        for i, (method, forecast) in enumerate(forecasts.items()):
            color = colors[i % len(colors)]
            ax.plot(forecast_dates, forecast, 
                   label=f"{method.title()} Forecast", 
                   color=color, linewidth=2, linestyle='--')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add vertical line separating historical and forecast data
        ax.axvline(x=last_date, color='black', linestyle=':', alpha=0.7)
        
        # Format x-axis for dates
        if isinstance(data.index, pd.DatetimeIndex):
            ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Forecast comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_seasonal_decomposition(
        self,
        data: pd.Series,
        period: int = 12,
        title: str = "Seasonal Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot seasonal decomposition of time series.
        
        Args:
            data: Time series data
            period: Seasonal period
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            
            decomposition = seasonal_decompose(data, model='additive', period=period)
            
            fig, axes = plt.subplots(4, 1, figsize=self.config.get("figure_size", [12, 10]))
            
            # Original data
            decomposition.observed.plot(ax=axes[0], title="Original", color='blue')
            axes[0].grid(True, alpha=0.3)
            
            # Trend
            decomposition.trend.plot(ax=axes[1], title="Trend", color='red')
            axes[1].grid(True, alpha=0.3)
            
            # Seasonal
            decomposition.seasonal.plot(ax=axes[2], title="Seasonal", color='green')
            axes[2].grid(True, alpha=0.3)
            
            # Residual
            decomposition.resid.plot(ax=axes[3], title="Residual", color='purple')
            axes[3].grid(True, alpha=0.3)
            
            plt.suptitle(title, fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=300)
                logger.info(f"Seasonal decomposition plot saved to {save_path}")
            
            plt.show()
            
        except ImportError:
            logger.error("statsmodels not available for seasonal decomposition")
            raise
    
    def plot_correlation_analysis(
        self,
        data: pd.Series,
        max_lags: int = 50,
        title: str = "Autocorrelation Analysis",
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot autocorrelation and partial autocorrelation functions.
        
        Args:
            data: Time series data
            max_lags: Maximum number of lags to plot
            title: Plot title
            save_path: Path to save the plot
        """
        try:
            from statsmodels.tsa.stattools import acf, pacf
            from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
            
            fig, axes = plt.subplots(2, 1, figsize=self.config.get("figure_size", [12, 8]))
            
            # Autocorrelation function
            plot_acf(data, lags=max_lags, ax=axes[0], title="Autocorrelation Function")
            
            # Partial autocorrelation function
            plot_pacf(data, lags=max_lags, ax=axes[1], title="Partial Autocorrelation Function")
            
            plt.suptitle(title, fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=300)
                logger.info(f"Correlation analysis plot saved to {save_path}")
            
            plt.show()
            
        except ImportError:
            logger.error("statsmodels not available for correlation analysis")
            raise
    
    def create_dashboard(
        self,
        data: pd.Series,
        trends: Dict[str, np.ndarray],
        detrended: np.ndarray,
        anomaly_scores: np.ndarray,
        anomaly_labels: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a comprehensive dashboard with multiple plots.
        
        Args:
            data: Original time series data
            trends: Dictionary of trend components
            detrended: Detrended time series
            anomaly_scores: Anomaly scores
            anomaly_labels: Anomaly labels
            save_path: Path to save the dashboard
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Create subplots
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Original vs Trends
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(data.index, data.values, label="Original Data", alpha=0.7, linewidth=1)
        colors = ['red', 'green', 'blue']
        for i, (name, trend) in enumerate(trends.items()):
            if i < len(colors):
                ax1.plot(data.index, trend, label=f"{name.title()} Trend", 
                        color=colors[i], linewidth=2)
        ax1.set_title("Original Data vs Trend Components", fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Detrended data
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(data.index, detrended, color='green', linewidth=1)
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.set_title("Detrended Time Series", fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Anomaly detection
        ax3 = fig.add_subplot(gs[1, 1])
        normal_mask = anomaly_labels == 1
        anomaly_mask = anomaly_labels == 0
        ax3.plot(data.index[normal_mask], data.values[normal_mask], 
                'o', color='blue', alpha=0.6, markersize=2, label='Normal')
        ax3.plot(data.index[anomaly_mask], data.values[anomaly_mask], 
                'o', color='red', alpha=0.8, markersize=4, label='Anomaly')
        ax3.set_title("Anomaly Detection", fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Anomaly scores
        ax4 = fig.add_subplot(gs[2, :])
        ax4.plot(data.index, anomaly_scores, color='purple', alpha=0.7)
        ax4.set_title("Anomaly Scores", fontweight='bold')
        ax4.set_xlabel("Date", fontsize=12)
        ax4.grid(True, alpha=0.3)
        
        # Format x-axis for dates
        if isinstance(data.index, pd.DatetimeIndex):
            for ax in [ax1, ax2, ax3, ax4]:
                ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle("Time Series Trend Analysis Dashboard", fontsize=18, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            logger.info(f"Dashboard saved to {save_path}")
        
        plt.show()


def main():
    """Main function for demonstration."""
    # This would typically be called from the main trend analyzer
    pass


if __name__ == "__main__":
    main()
