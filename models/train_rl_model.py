import pandas as pd
import numpy as np
from models.rl_model import train_rl_model, test_rl_model
from models.lstm_model import LSTMTradingModel
from sklearn.preprocessing import MinMaxScaler
import logging
import MetaTrader5 as mt5
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_timeframe(timeframe_str: str) -> int:
    """
    Convert timeframe string to MT5 constant.

    :param timeframe_str: Timeframe string (e.g., "H1", "M15").
    :return: MT5 timeframe constant.
    """
    timeframe_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
        "W1": mt5.TIMEFRAME_W1,
        "MN1": mt5.TIMEFRAME_MN1,
    }
    return timeframe_map.get(timeframe_str.upper(), mt5.TIMEFRAME_H1)  # Default to H1 if not found


def fetch_historical_data(symbol: str, timeframe: int, lookback: int, max_retries: int = 3, delay: int = 2) -> pd.DataFrame:
    """
    Fetch historical data from MT5 with retry mechanism.

    :param symbol: Trading symbol (e.g., "EURUSD").
    :param timeframe: MT5 timeframe constant (e.g., mt5.TIMEFRAME_H1).
    :param lookback: Number of historical data points to fetch.
    :param max_retries: Maximum number of retries for MT5 initialization.
    :param delay: Delay between retries in seconds.
    :return: DataFrame with historical data.
    """
    for attempt in range(max_retries):
        try:
            # Initialize MT5
            if not mt5.initialize():
                logging.error(f"Attempt {attempt + 1}: Failed to initialize MT5.")
                time.sleep(delay)
                continue

            # Log in to MT5 account (if required)
            account = 2594345 # Replace with your MT5 account number
            password = "rL5c30!7"  # Replace with your MT5 password
            server = "DooTechnology-Demo"  # Replace with your MT5 server

            authorized = mt5.login(account, password, server)
            if not authorized:
                logging.error(f"Attempt {attempt + 1}: Failed to log in to MT5 account.")
                time.sleep(delay)
                continue

            # Fetch historical data
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, lookback)
            if rates is None:
                logging.error(f"Attempt {attempt + 1}: Failed to fetch historical data for {symbol}.")
                time.sleep(delay)
                continue

            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            return df

        except Exception as e:
            logging.error(f"Attempt {attempt + 1}: Error fetching historical data: {e}")
            time.sleep(delay)
        finally:
            mt5.shutdown()

    logging.error(f"Failed to fetch historical data for {symbol} after {max_retries} attempts.")
    return None


def train_and_test_rl(symbol: str = "EURUSD", timeframe: str = "H1", lookback: int = 1000):
    """
    Train and test the RL model using historical data and LSTM predictions.

    :param symbol: Trading symbol (e.g., "EURUSD").
    :param timeframe: Timeframe for historical data (e.g., "H1").
    :param lookback: Number of historical data points to fetch.
    """
    try:
        # Step 1: Fetch historical data
        logging.info(f"Fetching historical data for {symbol} ({timeframe})...")

        # Convert timeframe string to MT5 constant
        mt5_timeframe = parse_timeframe(timeframe)
        logging.info(f"Parsed timeframe: {mt5_timeframe}")  # Debug logging

        df = fetch_historical_data(symbol, mt5_timeframe, lookback)

        if df is None or df.empty:
            raise ValueError("Failed to fetch historical data.")

        # Step 2: Preprocess data for LSTM
        logging.info("Preprocessing data for LSTM...")
        scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        X, y, _, _ = LSTMTradingModel.preprocess_data(df, lookback=lookback)

        # Step 3: Load LSTM model and generate predictions
        logging.info("Loading LSTM model and generating predictions...")
        lstm_model = LSTMTradingModel("models/best_lstm_model.pth")
        lstm_predictions = lstm_model.predict(X)
        lstm_predictions = target_scaler.inverse_transform(lstm_predictions.reshape(-1, 1)).flatten()

        # Ensure predictions match the length of the DataFrame
        if len(lstm_predictions) != len(df) - lookback:
            raise ValueError("LSTM predictions length mismatch with DataFrame.")

        # Step 4: Train the RL model
        logging.info("Training RL model...")
        rl_model = train_rl_model(df.iloc[lookback:], lstm_predictions, total_timesteps=100000)

        # Step 5: Test the RL model
        logging.info("Testing RL model...")
        sharpe_ratio = test_rl_model(rl_model, df.iloc[lookback:], lstm_predictions, silent=False)
        logging.info(f"Sharpe Ratio: {sharpe_ratio:.2f}")

    except Exception as e:
        logging.error(f"Error in train_and_test_rl: {e}")
        raise


# Run the training and testing pipeline
if __name__ == "__main__":
    train_and_test_rl(symbol="EURUSD", timeframe="H1", lookback=1000)




