import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
import os
import pytz  # For timezone handling

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define timezone for Nigeria (Africa/Lagos)
LOCAL_TZ = pytz.timezone('Africa/Lagos')

class LSTMTradingModel(nn.Module):
    """
    LSTM model using PyTorch with integrated preprocessing.
    """
    def __init__(self, model_path, input_size, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        """
        Initialize the LSTM model.

        :param model_path: Path to the saved model weights
        :param input_size: Number of input features
        :param hidden_size: Number of hidden units (default: 50)
        :param num_layers: Number of LSTM layers (default: 2)
        :param output_size: Output size (default: 1 for regression)
        :param dropout: Dropout rate (default: 0.2)
        """
        super(LSTMTradingModel, self).__init__()
        self.model_path = model_path
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.scaler = MinMaxScaler()

        # Define the LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)

        # Define the fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 25),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(25, output_size)
        )

        # Load the model weights if the file exists
        if os.path.exists(self.model_path):
            self.load_state_dict(torch.load(self.model_path, map_location='cpu'))
            self.eval()  # Set the model to evaluation mode
            logging.info(f"Model loaded successfully from {self.model_path}")
        else:
            logging.warning(f"Model file '{self.model_path}' not found. Train the model first.")

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for the dataset.
        Override this method with your specific indicator calculations.
        """
        # Add your indicator calculations here
        # Example:
        # df['SMA'] = df['close'].rolling(window=20).mean()
        return df

    def preprocess_data(self, df: pd.DataFrame, lookback: int, features: list, for_training: bool = False):
        """
        Preprocess data for LSTM prediction or training:
        - Calculate indicators
        - Normalize the data
        - Create sequences

        :param df: Input DataFrame containing the data
        :param lookback: Number of time steps to look back
        :param features: List of features to use for prediction
        :param for_training: If True, create multiple sequences for training; else, create a single sequence for prediction
        :return: Preprocessed data (X) and scaler object
        """
        if df.empty:
            logging.error("DataFrame is empty. Cannot preprocess data.")
            return np.zeros((1, lookback, len(features))), self.scaler

        # Ensure the 'time' column is in the correct format and timezone
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
            df['time'] = df['time'].dt.tz_localize('UTC').dt.tz_convert(LOCAL_TZ)  # Convert to Africa/Lagos timezone

        # Calculate indicators
        df = self.calculate_indicators(df)

        # Ensure all features are present
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            logging.warning(f"Missing features: {missing_features}. Filling with zeros.")
            for f in missing_features:
                df.loc[:, f] = 0.0  # Use .loc to explicitly set values

        # Check if there's enough data for the lookback period
        if len(df) < lookback:
            logging.error(f"Not enough data for lookback period. Required: {lookback}, Available: {len(df)}")
            return np.zeros((1, lookback, len(features))), self.scaler

        # Select only the required features
        data = df[features].values

        # Normalize the data
        scaled_data = self.scaler.fit_transform(data)

        # Create sequences
        if for_training:
            # Create multiple sequences for training
            X = []
            for i in range(lookback, len(scaled_data)):
                X.append(scaled_data[i - lookback:i, :])
            X = np.array(X)
        else:
            # Create a single sequence for prediction
            sequence = scaled_data[-lookback:]
            X = sequence.reshape(1, lookback, -1)

        return X, self.scaler

    def evaluate_model(self, X, y, scaler, target_scaler):
        """
        Evaluate the LSTM model.

        :param X: Input data (features)
        :param y: Target data (labels)
        :param scaler: Scaler used for features
        :param target_scaler: Scaler used for target
        :return: RMSE, MAE, and R² scores
        """
        self.eval()  # Set to evaluation mode
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            predictions = self(X_tensor).cpu().numpy()

        # Reshape predictions and targets to 2D arrays
        predictions = predictions.reshape(-1, 1)  # Shape: (n_samples, 1)
        y = y.reshape(-1, 1)  # Shape: (n_samples, 1)

        # Inverse transform the predictions and targets
        predictions = target_scaler.inverse_transform(predictions)
        y = target_scaler.inverse_transform(y)

        # Calculate metrics
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y, predictions))
        mae = mean_absolute_error(y, predictions)  # Removed extra parenthesis
        r2 = r2_score(y, predictions)  # Removed extra parenthesis
        return rmse, mae, r2

    def forward(self, x):
        """
        Forward pass through the LSTM model.

        :param x: Input tensor of shape (batch_size, sequence_length, input_size)
        :return: Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

    def predict_future_prices(self, X_test, future_steps=10, target_scaler=None):
        """
        Predict future prices using the trained LSTM model.

        :param X_test: Input data for prediction
        :param future_steps: Number of future steps to predict (default: 10)
        :param target_scaler: Scaler used for the target variable (e.g., 'close' prices)
        :return: Predicted future prices as a 1D array
        """
        if target_scaler is None:
            raise ValueError("target_scaler must be provided for inverse transformation.")

        self.eval()  # Set to evaluation mode
        predictions = []
        last_sequence = torch.tensor(X_test[-1], dtype=torch.float32).unsqueeze(0).to(next(self.parameters()).device)

        for _ in range(future_steps):
            with torch.no_grad():
                next_step = self(last_sequence).cpu().numpy()  # Get prediction as NumPy array
                next_step_tensor = torch.tensor(next_step, dtype=torch.float32)  # Convert to PyTorch tensor
                predictions.append(next_step[0, 0])

            # Update the sequence with the predicted value
            last_sequence = torch.roll(last_sequence, shifts=-1, dims=1)
            last_sequence[0, -1, -1] = next_step_tensor[0, 0]  # Assign PyTorch tensor value

        # Inverse transform the predictions using the target_scaler
        predictions = target_scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
        return predictions.flatten()

    def calculate_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate On-Balance Volume (OBV) for the given DataFrame.

        :param df: DataFrame containing price data (must have 'close' and 'volume' columns)
        :return: DataFrame with OBV added as a new column
        """
        obv = np.zeros(len(df))
        obv[0] = df['volume'].iloc[0]

        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i - 1]:
                obv[i] = obv[i - 1] + df['volume'].iloc[i]
            elif df['close'].iloc[i] < df['close'].iloc[i - 1]:
                obv[i] = obv[i - 1] - df['volume'].iloc[i]
            else:
                obv[i] = obv[i - 1]

        df['obv'] = obv
        return df

    def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
        """
        Calculate Supertrend indicator for the given DataFrame.
        """
        # Debug: Check if required columns exist
        required_columns = ['high', 'low', 'close']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"DataFrame must contain the following columns: {required_columns}")

        # Calculate ATR (Average True Range)
        df['atr'] = df['high'] - df['low']
        df['atr'] = df['atr'].rolling(window=period).mean()

        # Debug: Check ATR calculation
        print("ATR calculated:", df['atr'].head())

        # Calculate basic upper and lower bands
        df['basic_upper'] = (df['high'] + df['low']) / 2 + multiplier * df['atr']
        df['basic_lower'] = (df['high'] + df['low']) / 2 - multiplier * df['atr']

        # Debug: Check basic bands
        print("Basic Upper Band:", df['basic_upper'].head())
        print("Basic Lower Band:", df['basic_lower'].head())

        # Calculate final upper and lower bands
        df['final_upper'] = 0.0
        df['final_lower'] = 0.0
        for i in range(1, len(df)):
            if df['close'].iloc[i - 1] <= df['final_upper'].iloc[i - 1]:
                df['final_upper'].iloc[i] = min(df['basic_upper'].iloc[i], df['final_upper'].iloc[i - 1])
            else:
                df['final_upper'].iloc[i] = df['basic_upper'].iloc[i]

            if df['close'].iloc[i - 1] >= df['final_lower'].iloc[i - 1]:
                df['final_lower'].iloc[i] = max(df['basic_lower'].iloc[i], df['final_lower'].iloc[i - 1])
            else:
                df['final_lower'].iloc[i] = df['basic_lower'].iloc[i]

        # Debug: Check final bands
        print("Final Upper Band:", df['final_upper'].head())
        print("Final Lower Band:", df['final_lower'].head())

        # Calculate Supertrend
        df['supertrend'] = 0.0
        for i in range(1, len(df)):
            if df['close'].iloc[i - 1] <= df['final_upper'].iloc[i - 1]:
                df['supertrend'].iloc[i] = df['final_upper'].iloc[i]
            else:
                df['supertrend'].iloc[i] = df['final_lower'].iloc[i]

        # Debug: Check Supertrend column
        print("Supertrend calculated:", df['supertrend'].head())

        return df