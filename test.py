# test.py

import MetaTrader5 as mt5
import logging
import numpy as np
import pandas as pd
import json
from data_fetcher import fetch_historical_data, fetch_live_data, merge_live_with_historical
from indicators.indicators import (
    calculate_ema, calculate_rsi, calculate_macd, calculate_bollinger_bands,
    calculate_ichimoku_cloud, calculate_fibonacci_retracement, calculate_atr,
    calculate_vwap, calculate_stochastic_oscillator, calculate_parabolic_sar,
    calculate_dmi, calculate_cci, calculate_donchian_channels, calculate_supertrend,
    calculate_keltner_channels
)
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from models.rl_model import train_rl_model, test_rl_model, EnhancedTradingEnv
# from models.rl_model import EnhancedTradingEnv
from patterns.candlestick import (
    detect_doji, detect_engulfing, detect_hammer, detect_shooting_star,
    detect_morning_star, detect_evening_star, detect_harami,
    detect_piercing_line, detect_dark_cloud_cover
)
from patterns.chart_patterns import detect_triangles, detect_head_and_shoulders, detect_flags
from strategies.risk_management import RiskManagement
from mt5_connection import initialize_mt5, shutdown_mt5
from models.lstm_model import preprocess_data, train_lstm_model, evaluate_model, predict_future_prices
from strategies.support_resistance import calculate_pivot_points, calculate_recent_highs_lows
from strategies.smc import detect_liquidity_zones, detect_institutional_footprints, detect_order_blocks, detect_imbalances
from tensorflow.keras.models import load_model

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config():
    """
    Load configurations from config.json.
    """
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error("config.json not found. Please create the file.")
        return None
    except json.JSONDecodeError:
        logging.error("Invalid config.json. Please check the file format.")
        return None

def test_lstm_model(df, model_path='best_lstm_model.keras'):
    """
    Test the LSTM model for trend prediction.
    """
    # Preprocess data for LSTM
    X, y, scaler, target_scaler = preprocess_data(df, lookback=60)  # Get both scalers

    # Split into training, validation, and testing sets
    train_size = int(len(X) * 0.7)  # 70% for training
    val_size = int(len(X) * 0.15)   # 15% for validation
    test_size = len(X) - train_size - val_size  # Remaining 15% for testing

    # Ensure no overlap
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size + val_size], y[train_size:train_size + val_size]
    X_test, y_test = X[train_size + val_size:], y[train_size + val_size:]

    # Log the sizes of each set
    logging.info(f"Training set size: {len(X_train)}")
    logging.info(f"Validation set size: {len(X_val)}")
    logging.info(f"Test set size: {len(X_test)}")

    # Load the pre-trained LSTM model
    logging.info("Loading pre-trained LSTM model...")
    model = load_model(model_path)

    # Evaluate the model
    logging.info("Evaluating LSTM model...")
    rmse, mae, r2 = evaluate_model(model, X_test, y_test, scaler, target_scaler)  # Unpack all three values
    logging.info(f"RMSE: {rmse}, MAE: {mae}, R²: {r2}")

    # Predict future prices for the entire dataset
    logging.info("Predicting future prices for the entire dataset...")
    lstm_predictions = model.predict(X)  # Predict for all sequences
    lstm_predictions = target_scaler.inverse_transform(lstm_predictions.reshape(-1, 1)).flatten()  # Inverse transform

    # Align lstm_predictions with the original data
    # The LSTM predictions start after the lookback window, so we need to pad the beginning
    lookback = 60  # Same as used in preprocess_data
    lstm_predictions = np.concatenate([np.zeros(lookback), lstm_predictions])

    # Ensure the length of lstm_predictions matches the length of the original data
    if len(lstm_predictions) < len(df):
        # Pad with zeros if necessary
        padding = np.zeros(len(df) - len(lstm_predictions))
        lstm_predictions = np.concatenate([lstm_predictions, padding])
    elif len(lstm_predictions) > len(df):
        # Truncate if necessary
        lstm_predictions = lstm_predictions[:len(df)]

    # Predict future prices for the next 10 steps (optional)
    future_steps = 10  # Number of future steps to predict
    future_predictions = predict_future_prices(model, target_scaler, X_test, future_steps)
    logging.info(f"Predicted future prices for the next {future_steps} steps: {future_predictions}")

    return model, scaler, X_test, target_scaler, lstm_predictions
# def test_rl_model(model_path: str, df: pd.DataFrame, lstm_predictions: np.ndarray):
#     """
#     Test and evaluate the RL trading model with LSTM predictions.
#     """
#     # Load the trained RL model
#     logging.info("Loading RL model...")
#     model = PPO.load(model_path)

#     # Create the trading environment with LSTM predictions
#     env = EnhancedTradingEnv(df, lstm_predictions)
#     env = DummyVecEnv([lambda: env])

#     # Test the model
#     obs = env.reset()
#     portfolio_values = []
#     daily_returns = []
#     trades = []
#     position_holding_times = []

#     while True:
#         action, _ = model.predict(obs)
#         obs, reward, done, info = env.step(action)

#         # Access the underlying environment to retrieve attributes
#         underlying_env = env.envs[0]  # Access the first (and only) environment in the DummyVecEnv

#         # Log metrics
#         portfolio_values.append(underlying_env.balance)
#         daily_returns.append((underlying_env.balance / portfolio_values[-2] - 1) if len(portfolio_values) > 1 else 0)
#         trades.append(action)
#         position_holding_times.append(underlying_env.position_holding_time)

#         if done:
#             # Calculate metrics
#             total_return = (underlying_env.balance / underlying_env.initial_balance - 1) * 100
#             sharpe_ratio = (np.mean(daily_returns) - 0) / np.std(daily_returns)  # Assuming risk-free rate = 0
#             max_drawdown = (max(portfolio_values) - min(portfolio_values)) / max(portfolio_values)
#             win_rate = (sum(np.array(daily_returns) > 0) / len(daily_returns)) * 100

#             logging.info(f"Final Balance: ${underlying_env.balance:.2f}")
#             logging.info(f"Total Return: {total_return:.2f}%")
#             logging.info(f"Sharpe Ratio: {sharpe_ratio:.2f}")
#             logging.info(f"Max Drawdown: {max_drawdown * 100:.2f}%")
#             logging.info(f"Win Rate: {win_rate:.2f}%")
#             break

def test_support_resistance(df):
    """
    Test support and resistance levels on the DataFrame.
    """
    df = calculate_pivot_points(df)
    df = calculate_recent_highs_lows(df)
    return df

def test_smc_concepts(df):
    """
    Test Smart Money Concepts (SMC) on the DataFrame.
    """
    df = detect_liquidity_zones(df)
    df = detect_institutional_footprints(df)
    df = detect_order_blocks(df)
    df = detect_imbalances(df)
    return df

def test_indicators(df):
    """
    Test technical indicators on the DataFrame.
    """
    df = calculate_ema(df, period=20)
    df = calculate_rsi(df, period=14)
    df = calculate_macd(df)
    df = calculate_bollinger_bands(df)
    df = calculate_ichimoku_cloud(df)
    df = calculate_fibonacci_retracement(df)
    df = calculate_atr(df)
    df = calculate_vwap(df)
    df = calculate_stochastic_oscillator(df)
    df = calculate_parabolic_sar(df)
    df = calculate_dmi(df)
    df = calculate_cci(df)
    df = calculate_donchian_channels(df)
    df = calculate_supertrend(df)
    df = calculate_keltner_channels(df)
    return df

def test_candlestick_patterns(df):
    """
    Test candlestick pattern detection on the DataFrame.
    """
    df = detect_doji(df)
    df = detect_engulfing(df)
    df = detect_hammer(df)
    df = detect_shooting_star(df)
    df = detect_morning_star(df)
    df = detect_evening_star(df)
    df = detect_harami(df)
    df = detect_piercing_line(df)
    df = detect_dark_cloud_cover(df)
    return df

def test_chart_patterns(df):
    """
    Test chart pattern detection on the DataFrame.
    """
    df = detect_triangles(df)
    df = detect_head_and_shoulders(df)
    df = detect_flags(df)
    return df

def test_risk_management(df):
    """
    Test risk management calculations.
    """
    risk_manager = RiskManagement(account_balance=10000, risk_per_trade=0.01)
    entry_price = df['close'].iloc[-1]  # Use the latest close price as entry price
    stop_loss_price = entry_price * 0.99  # Assume a 1% stop-loss
    position_size = risk_manager.calculate_position_size(entry_price, stop_loss_price)
    logging.info(f"Position Size: {position_size:.2f}")

def main():
    """
    Main function to test all functionality.
    """
    # Load configurations
    config = load_config()
    if not config:
        return

    # Initialize MT5 connection
    if not initialize_mt5(config["mt5_account"]):
        logging.error("Failed to initialize MT5. Exiting.")
        return

    # Fetch historical data
    symbol = config["bot_settings"]["symbols"][0]  # Use the first symbol in the list
    timeframe = mt5.TIMEFRAME_H1  # 1-hour timeframe
    num_bars = 90000  
    historical_data = fetch_historical_data(symbol, timeframe, num_bars)

    if historical_data.empty:
        logging.error("No historical data fetched. Exiting.")
        return

    # Fetch live data
    live_data = fetch_live_data(symbol, mt5.TIMEFRAME_M1)  # 1-minute timeframe for live data

    if live_data.empty:
        logging.warning("No live data fetched. Proceeding with historical data only.")
    else:
        # Merge live data with historical data
        historical_data = merge_live_with_historical(historical_data, live_data)

    # Test indicators
    historical_data = test_indicators(historical_data)

    # Test candlestick patterns
    historical_data = test_candlestick_patterns(historical_data)

    # Test chart patterns
    historical_data = test_chart_patterns(historical_data)

    # Test SMC concepts
    historical_data = test_smc_concepts(historical_data)

    # Test support and resistance levels
    historical_data = test_support_resistance(historical_data)
    
    # Clean data: Remove any rows with NaN values
    historical_data.dropna(inplace=True)
    historical_data.reset_index(drop=True, inplace=True)

    # Test LSTM model using the pre-trained model
    lstm_model, scaler, X_test, target_scaler, lstm_predictions = test_lstm_model(historical_data, model_path='best_lstm_model.keras')

    
    # Test the Trading Environment
    logging.info("Testing the Trading Environment...")
    env = EnhancedTradingEnv(historical_data, lstm_predictions)
    obs, _ = env.reset()
    for _ in range(10000):  # Test for 10,000 steps
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        if done:
            break

    # Train and test RL model
    rl_model = train_rl_model(historical_data, lstm_predictions, total_timesteps=1e6)
    test_rl_model(rl_model, historical_data, lstm_predictions)

    # # Test and evaluate the RL model with LSTM predictions
    # test_rl_model("rl_trading_model.zip", historical_data, lstm_predictions)

    

    # Test risk management
    test_risk_management(historical_data)

    # Display the DataFrame with calculated indicators and patterns
    logging.info("DataFrame with Indicators and Patterns:")
    print(historical_data.tail())  # Display the last few rows for verification

    # Shutdown MT5 connection
    shutdown_mt5()

if __name__ == "__main__":
    main()