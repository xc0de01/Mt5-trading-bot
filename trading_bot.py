import os
import json
import logging
import MetaTrader5 as mt5
from models.lstm_model import LSTMTradingModel
from strategies.risk_management import RiskManagement
from data_fetcher import fetch_live_data
from mt5_connection import initialize_mt5, shutdown_mt5
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import time


# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(config_file="config.json"):
    """
    Load configuration from a JSON file.

    :param config_file: Path to the configuration file (default: "config.json").
    :return: Dictionary containing the configuration.
    """
    try:
        with open(config_file, "r") as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        logging.error(f"Configuration file '{config_file}' not found.")
        return None
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in '{config_file}'.")
        return None
    except Exception as e:
        logging.error(f"Error loading configuration: {e}")
        return None

def fetch_live_datas(symbol, timeframe, start_pos=0, count=10, max_retries=3, delay=2):
    """
    Fetch live data with retry mechanism.

    :param symbol: Trading symbol (e.g., EURUSD).
    :param timeframe: Chart timeframe (e.g., M1).
    :param start_pos: Starting position for data fetch.
    :param count: Number of candles to fetch.
    :param max_retries: Maximum number of retries.
    :param delay: Delay between retries in seconds.
    :return: DataFrame with live data or None if failed.
    """
    for attempt in range(max_retries):
        try:
            rates = mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)
            if rates is not None:
                return pd.DataFrame(rates)
            logging.warning(f"Attempt {attempt + 1} failed for {symbol}. Retrying in {delay} seconds...")
        except Exception as e:
            logging.error(f"Attempt {attempt + 1} failed for {symbol}: {e}")
        time.sleep(delay)
    logging.error(f"Failed to fetch live data for {symbol} after {max_retries} attempts.")
    return None

def preprocess_data(data, lookback=60):
    """
    Preprocess the data for the LSTM model.

    :param data: DataFrame containing the live data.
    :param lookback: Number of time steps to look back (default: 60).
    :return: Tuple containing (X, y, scaler, target_scaler).
    """
    # Ensure the data is in the correct format
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Data must be a pandas DataFrame.")

    # Normalize the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # Prepare the input features (X) and target (y)
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i])
        y.append(scaled_data[i, 0])  # Assuming the target is the 'close' price

    X, y = np.array(X), np.array(y)

    # Reshape X to be compatible with LSTM input shape (samples, time steps, features)
    X = np.reshape(X, (X.shape[0], X.shape[1], data.shape[1]))

    # Normalize the target separately
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    y = target_scaler.fit_transform(y.reshape(-1, 1))

    return X, y, scaler, target_scaler

def predict_future_prices(model, target_scaler, X, future_steps=10, device=None):
    """
    Predict future prices using the LSTM model.

    :param model: The trained LSTM model.
    :param target_scaler: Scaler used for the target variable.
    :param X: Input data for the model.
    :param future_steps: Number of future steps to predict (default: 10).
    :param device: The device to use for predictions (e.g., "cuda" or "cpu").
    :return: Array of predicted future prices.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()  # Set the model to evaluation mode
    predictions = []

    with torch.no_grad():
        for _ in range(future_steps):
            # Predict the next step
            X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
            pred = model(X_tensor)
            predictions.append(pred.cpu().numpy())

            # Update the input sequence with the new prediction
            X = np.append(X[:, 1:, :], [[pred.cpu().numpy()]], axis=1)

    # Inverse transform the predictions to get actual prices
    predictions = target_scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

    return predictions.flatten()

def execute_trade(symbol, order_type, volume, stop_loss, take_profit):
    """
    Execute a trade on MetaTrader 5.

    :param symbol: The trading symbol (e.g., "EURUSD").
    :param order_type: The type of order ("buy" or "sell").
    :param volume: The volume of the trade.
    :param stop_loss: The stop loss price.
    :param take_profit: The take profit price.
    """
    order_type = mt5.ORDER_TYPE_BUY if order_type == "buy" else mt5.ORDER_TYPE_SELL
    price = mt5.symbol_info_tick(symbol).ask if order_type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(symbol).bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "sl": stop_loss,
        "tp": take_profit,
        "deviation": 10,
        "magic": 234000,
        "comment": "LSTM Model Trade",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logging.error(f"Trade execution failed: {result.comment}")
    else:
        logging.info(f"Trade executed successfully: {result.comment}")

def main():
    """
    Main function to run the trading bot.
    """
    # Load configurations
    config = load_config()
    if config is None:
        logging.error("Failed to load configuration. Exiting.")
        exit()

    # Debugging: Print the loaded configuration
    logging.info("Loaded configuration:")
    logging.info(json.dumps(config, indent=4))

    # Check for required keys
    required_keys = ["mt5_account", "bot_settings"]
    for key in required_keys:
        if key not in config:
            logging.error(f"Error: Missing required key '{key}' in configuration.")
            exit()

    bot_settings_required_keys = ["symbols", "timeframe", "risk_percent", "stop_loss_pips", "take_profit_pips"]
    for key in bot_settings_required_keys:
        if key not in config["bot_settings"]:
            logging.error(f"Error: Missing required key '{key}' in bot_settings.")
            exit()

    # Extract configuration values
    MT5_ACCOUNT = config["mt5_account"]
    SYMBOLS = config["bot_settings"]["symbols"]
    TIMEFRAME = config["bot_settings"]["timeframe"]
    RISK_PER_TRADE = config["bot_settings"]["risk_percent"]
    STOP_LOSS_PIPS = config["bot_settings"]["stop_loss_pips"]
    TAKE_PROFIT_PIPS = config["bot_settings"]["take_profit_pips"]

    # Initialize MT5 connection
    if not initialize_mt5(MT5_ACCOUNT):
        logging.error("Failed to initialize MT5. Exiting.")
        exit()

    # Initialize the LSTM model
    input_size = 3  # Number of input features (must match the saved model)
    hidden_size = 50  # Number of hidden units (must match the saved model)
    num_layers = 2  # Number of LSTM layers (must match the saved model)
    output_size = 1  # Output size (1 for regression)



    # Define the path to the saved model
    model_folder = "models"  # Name of the subfolder containing the model file
    model_filename = "best_lstm_model.pth"
    model_path = os.path.join(model_folder, model_filename)

    # Debug: Print the model file path
    logging.info(f"Looking for model file at: {os.path.abspath(model_path)}")

    # Check if the model file exists

    if not os.path.exists(model_path):
        logging.error(f"Model file '{model_path}' not found. Train the model first.")
        exit()

    # Initialize the LSTM model
    lstm_model = LSTMTradingModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=output_size,
        model_path=model_path  # Pass the model_path argument
    )
    # Move the model to the appropriate device (CPU or GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model.to(device)

    # Initialize risk management
    risk_manager = RiskManagement(account_balance=10000, risk_per_trade=RISK_PER_TRADE)

    # Iterate over symbols and execute trades
    for SYMBOL in SYMBOLS:
        # Fetch live data
        live_data = fetch_live_data(SYMBOL, TIMEFRAME, num_bars=100)
        if live_data is None or live_data.empty:
            logging.error(f"Failed to fetch live data for {SYMBOL}. Skipping.")
            continue

        # Preprocess the data
        try:
            X, y, scaler, target_scaler = preprocess_data(live_data, lookback=60)
        except ValueError as e:
            logging.error(f"Error during data preprocessing for {SYMBOL}: {e}")
            continue

        # Predict future prices
        try:
            future_prices = predict_future_prices(lstm_model, target_scaler, X, future_steps=10, device=device)
            logging.info(f"Predicted future prices for {SYMBOL}: {future_prices}")
        except Exception as e:
            logging.error(f"Error during prediction for {SYMBOL}: {e}")
            continue

        # Execute trades based on predictions
        current_price = live_data['close'].iloc[-1]
        predicted_price = future_prices[-1]  # Use the last predicted price

        if predicted_price > current_price:  # Buy signal
            stop_loss = current_price - STOP_LOSS_PIPS * 0.0001  # Convert pips to price
            take_profit = current_price + TAKE_PROFIT_PIPS * 0.0001  # Convert pips to price
            volume = risk_manager.calculate_position_size(current_price, stop_loss)
            execute_trade(SYMBOL, "buy", volume, stop_loss, take_profit)
        elif predicted_price < current_price:  # Sell signal
            stop_loss = current_price + STOP_LOSS_PIPS * 0.0001  # Convert pips to price
            take_profit = current_price - TAKE_PROFIT_PIPS * 0.0001  # Convert pips to price
            volume = risk_manager.calculate_position_size(current_price, stop_loss)
            execute_trade(SYMBOL, "sell", volume, stop_loss, take_profit)

    # Shutdown MT5 connection
    shutdown_mt5()

if __name__ == "__main__":
    main()