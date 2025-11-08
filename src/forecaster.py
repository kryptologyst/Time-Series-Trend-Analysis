"""
Forecasting module for time series analysis.

This module provides comprehensive forecasting capabilities using various
statistical and machine learning methods including ARIMA, Prophet, LSTM, and more.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


class TimeSeriesForecaster:
    """
    A comprehensive forecasting class for time series data.
    
    This class provides methods for forecasting using various approaches
    including statistical methods (ARIMA, Prophet) and machine learning
    methods (LSTM, Linear Regression).
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the TimeSeriesForecaster.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.models: Dict[str, any] = {}
        self.forecasts: Dict[str, np.ndarray] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}
        
    def arima_forecast(
        self,
        data: pd.Series,
        forecast_horizon: int = 30,
        order: Optional[Tuple[int, int, int]] = None,
        seasonal_order: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Forecast using ARIMA model.
        
        Args:
            data: Time series data
            forecast_horizon: Number of periods to forecast
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal ARIMA order (P, D, Q, s)
            
        Returns:
            ARIMA forecast
        """
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            if order is None:
                order = self.config.get("models", {}).get("arima", {}).get("order", (1, 1, 1))
            
            if seasonal_order is not None:
                model = SARIMAX(data, order=order, seasonal_order=seasonal_order)
            else:
                model = ARIMA(data, order=order)
            
            fitted_model = model.fit()
            forecast = fitted_model.forecast(steps=forecast_horizon)
            
            self.models["arima"] = fitted_model
            self.forecasts["arima"] = forecast.values
            
            logger.info(f"ARIMA forecast completed with order {order}")
            return forecast.values
            
        except ImportError:
            logger.error("statsmodels not available for ARIMA forecasting")
            raise
        except Exception as e:
            logger.error(f"Error in ARIMA forecasting: {e}")
            raise
    
    def prophet_forecast(
        self,
        data: pd.Series,
        forecast_horizon: int = 30,
        yearly_seasonality: Optional[bool] = None,
        weekly_seasonality: Optional[bool] = None,
        daily_seasonality: Optional[bool] = None
    ) -> np.ndarray:
        """
        Forecast using Facebook Prophet.
        
        Args:
            data: Time series data
            forecast_horizon: Number of periods to forecast
            yearly_seasonality: Enable yearly seasonality
            weekly_seasonality: Enable weekly seasonality
            daily_seasonality: Enable daily seasonality
            
        Returns:
            Prophet forecast
        """
        try:
            from prophet import Prophet
            
            # Prepare data for Prophet
            df = pd.DataFrame({
                'ds': data.index,
                'y': data.values
            })
            
            # Initialize Prophet model
            prophet_config = self.config.get("models", {}).get("prophet", {})
            model = Prophet(
                yearly_seasonality=yearly_seasonality or prophet_config.get("yearly_seasonality", True),
                weekly_seasonality=weekly_seasonality or prophet_config.get("weekly_seasonality", True),
                daily_seasonality=daily_seasonality or prophet_config.get("daily_seasonality", False)
            )
            
            # Fit the model
            model.fit(df)
            
            # Make future dataframe
            future = model.make_future_dataframe(periods=forecast_horizon)
            
            # Make forecast
            forecast_df = model.predict(future)
            
            # Extract forecast values
            forecast = forecast_df['yhat'].tail(forecast_horizon).values
            
            self.models["prophet"] = model
            self.forecasts["prophet"] = forecast
            
            logger.info("Prophet forecast completed")
            return forecast
            
        except ImportError:
            logger.error("prophet not available. Install with: pip install prophet")
            raise
        except Exception as e:
            logger.error(f"Error in Prophet forecasting: {e}")
            raise
    
    def lstm_forecast(
        self,
        data: pd.Series,
        forecast_horizon: int = 30,
        sequence_length: Optional[int] = None,
        hidden_size: Optional[int] = None,
        num_layers: Optional[int] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Forecast using LSTM neural network.
        
        Args:
            data: Time series data
            forecast_horizon: Number of periods to forecast
            sequence_length: Length of input sequences
            hidden_size: Number of LSTM units
            num_layers: Number of LSTM layers
            epochs: Number of training epochs
            batch_size: Training batch size
            
        Returns:
            LSTM forecast
        """
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            from sklearn.preprocessing import StandardScaler
            
            # Get configuration
            lstm_config = self.config.get("models", {}).get("lstm", {})
            sequence_length = sequence_length or lstm_config.get("sequence_length", 60)
            hidden_size = hidden_size or lstm_config.get("hidden_size", 50)
            num_layers = num_layers or lstm_config.get("num_layers", 2)
            epochs = epochs or lstm_config.get("epochs", 100)
            batch_size = batch_size or lstm_config.get("batch_size", 32)
            
            # Prepare data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(data.values.reshape(-1, 1)).flatten()
            
            # Create sequences
            X, y = [], []
            for i in range(sequence_length, len(scaled_data)):
                X.append(scaled_data[i-sequence_length:i])
                y.append(scaled_data[i])
            
            X, y = np.array(X), np.array(y)
            
            # Convert to PyTorch tensors
            X_tensor = torch.FloatTensor(X).unsqueeze(-1)
            y_tensor = torch.FloatTensor(y)
            
            # Create data loader
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Define LSTM model
            class LSTMModel(nn.Module):
                def __init__(self, input_size=1, hidden_size=hidden_size, num_layers=num_layers):
                    super(LSTMModel, self).__init__()
                    self.hidden_size = hidden_size
                    self.num_layers = num_layers
                    self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
                    self.fc = nn.Linear(hidden_size, 1)
                
                def forward(self, x):
                    h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                    c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                    out, _ = self.lstm(x, (h0, c0))
                    out = self.fc(out[:, -1, :])
                    return out
            
            # Initialize model
            model = LSTMModel()
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            
            # Train the model
            model.train()
            for epoch in range(epochs):
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs.squeeze(), batch_y)
                    loss.backward()
                    optimizer.step()
                
                if epoch % 20 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {loss.item():.6f}")
            
            # Generate forecast
            model.eval()
            forecast = []
            last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
            last_sequence = torch.FloatTensor(last_sequence)
            
            with torch.no_grad():
                for _ in range(forecast_horizon):
                    pred = model(last_sequence)
                    forecast.append(pred.item())
                    
                    # Update sequence
                    new_sequence = torch.cat([last_sequence[:, 1:, :], pred.unsqueeze(0).unsqueeze(-1)], dim=1)
                    last_sequence = new_sequence
            
            # Inverse transform
            forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1)).flatten()
            
            self.models["lstm"] = model
            self.forecasts["lstm"] = forecast
            
            logger.info("LSTM forecast completed")
            return forecast
            
        except ImportError:
            logger.error("PyTorch not available. Install with: pip install torch")
            raise
        except Exception as e:
            logger.error(f"Error in LSTM forecasting: {e}")
            raise
    
    def linear_regression_forecast(
        self,
        data: pd.Series,
        forecast_horizon: int = 30,
        features: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Forecast using linear regression with engineered features.
        
        Args:
            data: Time series data
            forecast_horizon: Number of periods to forecast
            features: List of features to use
            
        Returns:
            Linear regression forecast
        """
        try:
            from sklearn.linear_model import LinearRegression
            
            if features is None:
                features = ['trend', 'lag_1', 'lag_7', 'rolling_mean_7', 'rolling_std_7']
            
            # Create feature matrix
            df = pd.DataFrame({'value': data.values})
            
            # Add trend
            df['trend'] = range(len(df))
            
            # Add lag features
            for lag in [1, 7]:
                df[f'lag_{lag}'] = df['value'].shift(lag)
            
            # Add rolling statistics
            df['rolling_mean_7'] = df['value'].rolling(window=7).mean()
            df['rolling_std_7'] = df['value'].rolling(window=7).std()
            
            # Remove rows with NaN values
            df = df.dropna()
            
            # Prepare features and target
            feature_cols = [col for col in features if col in df.columns]
            X = df[feature_cols].values
            y = df['value'].values
            
            # Fit model
            model = LinearRegression()
            model.fit(X, y)
            
            # Generate forecast
            forecast = []
            last_row = df.iloc[-1][feature_cols].values
            
            for i in range(forecast_horizon):
                # Predict next value
                pred = model.predict([last_row])[0]
                forecast.append(pred)
                
                # Update features for next prediction
                new_row = last_row.copy()
                new_row[0] += 1  # Update trend
                if 'lag_1' in feature_cols:
                    lag_1_idx = feature_cols.index('lag_1')
                    new_row[lag_1_idx] = pred
                if 'lag_7' in feature_cols and len(forecast) >= 7:
                    lag_7_idx = feature_cols.index('lag_7')
                    new_row[lag_7_idx] = forecast[-7]
                
                last_row = new_row
            
            self.models["linear_regression"] = model
            self.forecasts["linear_regression"] = np.array(forecast)
            
            logger.info("Linear regression forecast completed")
            return np.array(forecast)
            
        except Exception as e:
            logger.error(f"Error in linear regression forecasting: {e}")
            raise
    
    def evaluate_forecasts(
        self,
        actual: np.ndarray,
        forecasts: Dict[str, np.ndarray]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate forecast accuracy using various metrics.
        
        Args:
            actual: Actual values
            forecasts: Dictionary of forecasts
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        for method, forecast in forecasts.items():
            if len(forecast) != len(actual):
                logger.warning(f"Forecast length mismatch for {method}")
                continue
            
            mae = mean_absolute_error(actual, forecast)
            mse = mean_squared_error(actual, forecast)
            rmse = np.sqrt(mse)
            mape = np.mean(np.abs((actual - forecast) / actual)) * 100
            
            metrics[method] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'MAPE': mape
            }
            
            logger.info(f"{method} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%")
        
        self.metrics = metrics
        return metrics
    
    def ensemble_forecast(
        self,
        forecasts: Dict[str, np.ndarray],
        weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        Create ensemble forecast from multiple methods.
        
        Args:
            forecasts: Dictionary of forecasts
            weights: Weights for each method (if None, equal weights)
            
        Returns:
            Ensemble forecast
        """
        if not forecasts:
            raise ValueError("No forecasts provided for ensemble")
        
        # Use equal weights if not specified
        if weights is None:
            weights = {method: 1.0 / len(forecasts) for method in forecasts.keys()}
        
        # Ensure weights sum to 1
        total_weight = sum(weights.values())
        weights = {method: weight / total_weight for method, weight in weights.items()}
        
        # Create ensemble
        ensemble = np.zeros(len(list(forecasts.values())[0]))
        for method, forecast in forecasts.items():
            ensemble += weights[method] * forecast
        
        self.forecasts["ensemble"] = ensemble
        logger.info(f"Ensemble forecast created with weights: {weights}")
        
        return ensemble


def main():
    """Main function for demonstration."""
    # This would typically be called from the main trend analyzer
    pass


if __name__ == "__main__":
    main()
