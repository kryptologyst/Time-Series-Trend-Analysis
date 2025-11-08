"""
Streamlit web interface for Time Series Trend Analysis.

This module provides an interactive web interface for exploring time series
trend analysis, forecasting, and anomaly detection results.
"""

import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from src.trend_analyzer import TrendAnalyzer
from src.visualizer import TimeSeriesVisualizer
from src.forecaster import TimeSeriesForecaster

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Trend Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

def load_config() -> Dict:
    """Load configuration from YAML file."""
    try:
        config_path = Path("config/config.yaml")
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        st.error("Configuration file not found. Using default settings.")
        return {}

def initialize_components(config: Dict) -> tuple:
    """Initialize analyzer, visualizer, and forecaster components."""
    analyzer = TrendAnalyzer()
    analyzer.config = config
    
    visualizer = TimeSeriesVisualizer(config.get("visualization", {}))
    forecaster = TimeSeriesForecaster(config)
    
    return analyzer, visualizer, forecaster

def sidebar_data_selection() -> Dict:
    """Create sidebar for data selection and configuration."""
    st.sidebar.header("Data Configuration")
    
    data_source = st.sidebar.selectbox(
        "Data Source",
        ["Synthetic", "Yahoo Finance", "Upload File"],
        help="Choose the data source for analysis"
    )
    
    config = {}
    
    if data_source == "Synthetic":
        st.sidebar.subheader("Synthetic Data Parameters")
        config["data"] = {
            "source": "synthetic",
            "synthetic": {
                "length": st.sidebar.slider("Data Length", 100, 2000, 1000),
                "trend_type": st.sidebar.selectbox("Trend Type", ["linear", "quadratic", "exponential"]),
                "seasonality": st.sidebar.checkbox("Include Seasonality", True),
                "noise_level": st.sidebar.slider("Noise Level", 0.01, 0.5, 0.1),
                "seasonality_period": st.sidebar.slider("Seasonality Period", 7, 365, 12)
            }
        }
    
    elif data_source == "Yahoo Finance":
        st.sidebar.subheader("Yahoo Finance Parameters")
        symbol = st.sidebar.text_input("Stock Symbol", "AMZN", help="Enter stock symbol (e.g., AMZN, AAPL)")
        start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
        end_date = st.sidebar.date_input("End Date", pd.to_datetime("2023-01-01"))
        
        config["data"] = {
            "source": "yfinance",
            "symbol": symbol,
            "start_date": start_date.strftime("%Y-%m-%d"),
            "end_date": end_date.strftime("%Y-%m-%d")
        }
    
    elif data_source == "Upload File":
        st.sidebar.subheader("File Upload")
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload a CSV file with time series data"
        )
        
        if uploaded_file is not None:
            config["data"] = {
                "source": "file",
                "file": uploaded_file
            }
    
    return config

def sidebar_analysis_config() -> Dict:
    """Create sidebar for analysis configuration."""
    st.sidebar.header("Analysis Configuration")
    
    # Moving Average Configuration
    st.sidebar.subheader("Moving Average")
    ma_window = st.sidebar.slider("Moving Average Window", 5, 100, 30)
    
    # Polynomial Configuration
    st.sidebar.subheader("Polynomial Regression")
    poly_degree = st.sidebar.slider("Polynomial Degree", 1, 5, 2)
    
    # Anomaly Detection Configuration
    st.sidebar.subheader("Anomaly Detection")
    anomaly_method = st.sidebar.selectbox(
        "Anomaly Detection Method",
        ["isolation_forest", "statistical"]
    )
    contamination = st.sidebar.slider("Contamination Rate", 0.01, 0.3, 0.1)
    
    # Forecasting Configuration
    st.sidebar.subheader("Forecasting")
    forecast_horizon = st.sidebar.slider("Forecast Horizon", 7, 365, 30)
    forecast_methods = st.sidebar.multiselect(
        "Forecasting Methods",
        ["ARIMA", "Prophet", "LSTM", "Linear Regression"],
        default=["ARIMA", "Prophet"]
    )
    
    return {
        "models": {
            "moving_average": {"window": ma_window},
            "polynomial": {"degree": poly_degree},
            "arima": {"order": (1, 1, 1)},
            "prophet": {"yearly_seasonality": True, "weekly_seasonality": True},
            "lstm": {"sequence_length": 60, "hidden_size": 50, "epochs": 50}
        },
        "anomaly_detection": {
            "method": anomaly_method,
            "contamination": contamination
        },
        "forecast_horizon": forecast_horizon,
        "forecast_methods": forecast_methods
    }

def display_summary_statistics(analyzer: TrendAnalyzer):
    """Display summary statistics in a nice format."""
    st.subheader("Summary Statistics")
    
    stats = analyzer.get_summary_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Mean", f"{stats['mean']:.2f}")
        st.metric("Standard Deviation", f"{stats['std']:.2f}")
    
    with col2:
        st.metric("Minimum", f"{stats['min']:.2f}")
        st.metric("Maximum", f"{stats['max']:.2f}")
    
    with col3:
        st.metric("Skewness", f"{stats['skewness']:.3f}")
        st.metric("Kurtosis", f"{stats['kurtosis']:.3f}")
    
    with col4:
        st.metric("Trend Slope", f"{stats['trend_slope']:.6f}")
        trend_direction = "Increasing" if stats['trend_slope'] > 0 else "Decreasing" if stats['trend_slope'] < 0 else "Stable"
        st.metric("Trend Direction", trend_direction)

def display_forecast_metrics(forecaster: TimeSeriesForecaster):
    """Display forecasting metrics."""
    if not forecaster.metrics:
        return
    
    st.subheader("Forecast Evaluation Metrics")
    
    # Create metrics DataFrame
    metrics_df = pd.DataFrame(forecaster.metrics).T
    
    # Display metrics table
    st.dataframe(metrics_df, use_container_width=True)
    
    # Create bar chart for RMSE comparison
    if len(metrics_df) > 1:
        st.subheader("RMSE Comparison")
        st.bar_chart(metrics_df['RMSE'])

def main():
    """Main Streamlit application."""
    # Header
    st.markdown('<h1 class="main-header">📈 Time Series Trend Analysis</h1>', unsafe_allow_html=True)
    
    # Load configuration
    config = load_config()
    
    # Sidebar configuration
    data_config = sidebar_data_selection()
    analysis_config = sidebar_analysis_config()
    
    # Merge configurations
    config.update(data_config)
    config.update(analysis_config)
    
    # Initialize components
    analyzer, visualizer, forecaster = initialize_components(config)
    
    # Load data
    st.header("Data Loading")
    
    try:
        if config["data"]["source"] == "synthetic":
            data = analyzer.generate_synthetic_data()
            st.success(f"Generated synthetic data with {len(data)} observations")
        elif config["data"]["source"] == "yfinance":
            analyzer.load_data(config["data"]["symbol"])
            data = analyzer.data
            st.success(f"Loaded {config['data']['symbol']} data with {len(data)} observations")
        elif config["data"]["source"] == "file":
            uploaded_file = config["data"]["file"]
            df = pd.read_csv(uploaded_file)
            analyzer.load_data(df)
            data = analyzer.data
            st.success(f"Loaded file data with {len(data)} observations")
        
        # Display data info
        st.subheader("Data Overview")
        st.dataframe(data.head(10), use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return
    
    # Analysis tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "📈 Trend Analysis", 
        "🔍 Anomaly Detection", 
        "🔮 Forecasting", 
        "📋 Dashboard"
    ])
    
    with tab1:
        st.header("Data Overview")
        
        # Summary statistics
        display_summary_statistics(analyzer)
        
        # Basic plot
        st.subheader("Time Series Plot")
        st.line_chart(data)
        
        # Data statistics
        st.subheader("Data Statistics")
        st.dataframe(data.describe(), use_container_width=True)
    
    with tab2:
        st.header("Trend Analysis")
        
        # Perform trend analysis
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Compute Moving Average Trend"):
                ma_trend = analyzer.moving_average_trend()
                st.success("Moving average trend computed!")
        
        with col2:
            if st.button("Compute Polynomial Trend"):
                poly_trend = analyzer.polynomial_trend()
                st.success("Polynomial trend computed!")
        
        # Display trends
        if analyzer.trend_components:
            st.subheader("Trend Components")
            
            # Create comparison plot
            trends_to_plot = {}
            for name, trend in analyzer.trend_components.items():
                trends_to_plot[name] = trend
            
            visualizer.plot_original_vs_trends(
                data, 
                trends_to_plot,
                title="Original Data vs Trend Components"
            )
            
            # Detrending analysis
            if "polynomial" in analyzer.trend_components:
                st.subheader("Detrending Analysis")
                detrended = analyzer.detrend("polynomial")
                
                visualizer.plot_detrended_analysis(
                    data,
                    detrended,
                    analyzer.trend_components["polynomial"],
                    title="Detrending Analysis"
                )
    
    with tab3:
        st.header("Anomaly Detection")
        
        if st.button("Detect Anomalies"):
            with st.spinner("Detecting anomalies..."):
                anomaly_scores, anomaly_labels = analyzer.detect_anomalies()
                st.success("Anomaly detection completed!")
                
                # Display results
                st.subheader("Anomaly Detection Results")
                
                # Summary
                n_anomalies = np.sum(anomaly_labels == 0)
                n_normal = np.sum(anomaly_labels == 1)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Points", len(data))
                with col2:
                    st.metric("Anomalies", n_anomalies)
                with col3:
                    st.metric("Normal Points", n_normal)
                
                # Visualization
                visualizer.plot_anomaly_detection(
                    data,
                    anomaly_scores,
                    anomaly_labels,
                    title="Anomaly Detection Results"
                )
    
    with tab4:
        st.header("Forecasting")
        
        # Forecasting controls
        col1, col2 = st.columns(2)
        
        with col1:
            forecast_horizon = st.slider("Forecast Horizon", 7, 365, 30)
        
        with col2:
            selected_methods = st.multiselect(
                "Select Methods",
                ["ARIMA", "Prophet", "LSTM", "Linear Regression"],
                default=["ARIMA", "Prophet"]
            )
        
        if st.button("Generate Forecasts"):
            with st.spinner("Generating forecasts..."):
                forecasts = {}
                
                # Split data for evaluation
                split_point = int(len(data) * 0.8)
                train_data = data[:split_point]
                test_data = data[split_point:]
                
                # Generate forecasts
                for method in selected_methods:
                    try:
                        if method == "ARIMA":
                            forecast = forecaster.arima_forecast(train_data, forecast_horizon)
                        elif method == "Prophet":
                            forecast = forecaster.prophet_forecast(train_data, forecast_horizon)
                        elif method == "LSTM":
                            forecast = forecaster.lstm_forecast(train_data, forecast_horizon)
                        elif method == "Linear Regression":
                            forecast = forecaster.linear_regression_forecast(train_data, forecast_horizon)
                        
                        forecasts[method] = forecast
                        st.success(f"{method} forecast completed!")
                        
                    except Exception as e:
                        st.error(f"Error in {method} forecasting: {str(e)}")
                
                # Display forecasts
                if forecasts:
                    st.subheader("Forecast Results")
                    
                    # Plot forecasts
                    visualizer.plot_forecast_comparison(
                        train_data,
                        forecasts,
                        forecast_horizon,
                        title="Forecast Comparison"
                    )
                    
                    # Evaluate forecasts if test data is available
                    if len(test_data) >= forecast_horizon:
                        actual_test = test_data[:forecast_horizon].values
                        metrics = forecaster.evaluate_forecasts(actual_test, forecasts)
                        display_forecast_metrics(forecaster)
    
    with tab5:
        st.header("Comprehensive Dashboard")
        
        if st.button("Generate Complete Analysis"):
            with st.spinner("Generating comprehensive analysis..."):
                # Perform all analyses
                ma_trend = analyzer.moving_average_trend()
                poly_trend = analyzer.polynomial_trend()
                detrended = analyzer.detrend("polynomial")
                anomaly_scores, anomaly_labels = analyzer.detect_anomalies()
                
                # Create dashboard
                visualizer.create_dashboard(
                    data,
                    analyzer.trend_components,
                    detrended,
                    anomaly_scores,
                    anomaly_labels,
                    title="Time Series Analysis Dashboard"
                )
                
                st.success("Comprehensive analysis completed!")

if __name__ == "__main__":
    main()
