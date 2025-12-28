import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from models.lstm_model import LSTMTradingModel
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from data_fetcher import fetch_historical_data, fetch_live_data, merge_live_with_historical
from models.rl_model import EnhancedTradingEnv
from indicators.indicators import (
    calculate_ema, calculate_rsi, calculate_macd, calculate_bollinger_bands,
    calculate_ichimoku_cloud, calculate_fibonacci_retracement, calculate_atr,
    calculate_vwap, calculate_stochastic_oscillator, calculate_parabolic_sar,
    calculate_dmi, calculate_cci, calculate_donchian_channels, calculate_supertrend,
    calculate_keltner_channels
)
from strategies.smc import detect_liquidity_zones, detect_institutional_footprints, detect_order_blocks, \
    detect_imbalances, detect_consolidation
from strategies.support_resistance import calculate_pivot_points, calculate_recent_highs_lows
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def test_rl_model(model: PPO, df: pd.DataFrame, lstm_predictions: np.ndarray, silent: bool = False) -> float:
    """
    Comprehensive backtesting with advanced metrics.
    """
    # Debug: Print DataFrame columns
    logging.info("Columns in DataFrame before cleaning:")
    logging.info(df.columns.tolist())

    # Clean the DataFrame (handle NaN values)
    df = df.fillna(0)  # Fill NaN values with 0

    # Debug: Check for NaN values after cleaning
    nan_columns = df.columns[df.isna().any()].tolist()
    if nan_columns:
        logging.warning(f"Columns with NaN values after cleaning: {nan_columns}")

    # Create a DummyVecEnv and stack observations
    env = DummyVecEnv([lambda: EnhancedTradingEnv(df, lstm_predictions)])
    env = VecFrameStack(env, n_stack=4)  # Match the stacking used during training

    obs = env.reset()
    portfolio_values = []
    returns = []
    trades = []
    trade_durations = []  # Track trade durations
    current_trade_duration = 0  # Track duration of the current trade

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

        # Track trade duration
        if env.envs[0].position != 0:  # If a trade is open
            current_trade_duration += 1
        else:
            if current_trade_duration > 0:
                trade_durations.append(current_trade_duration)
            current_trade_duration = 0

        portfolio_values.append(env.envs[0].balance)
        returns.append((portfolio_values[-1] / portfolio_values[-2] - 1) if len(portfolio_values) > 1 else 0)
        trades.append(env.envs[0].position)

        if done:
            # Calculate performance metrics
            sharpe = (np.mean(returns) * 252) / (np.std(returns) * np.sqrt(252) + 1e-8)
            max_drawdown = (np.maximum.accumulate(portfolio_values) - portfolio_values).max()
            sortino = (np.mean(returns) * 252) / (np.std([r for r in returns if r < 0]) * np.sqrt(252) + 1e-8)
            avg_trade_duration = np.mean(trade_durations) if trade_durations else 0

            if not silent:
                logging.info("\n=== Backtest Results ===")
                logging.info(f"Initial Balance: ${portfolio_values[0]:,.2f}")
                logging.info(f"Final Balance: ${portfolio_values[-1]:,.2f}")
                logging.info(f"Total Return: {(portfolio_values[-1] / portfolio_values[0] - 1) * 100:.2f}%")
                logging.info(f"Annualized Sharpe: {sharpe:.2f}")
                logging.info(f"Sortino Ratio: {sortino:.2f}")
                logging.info(f"Max Drawdown: {max_drawdown / portfolio_values[0] * 100:.2f}%")
                logging.info(f"Win Rate: {(np.array(returns) > 0).mean() * 100:.2f}%")
                logging.info(f"Avg Trade Duration: {avg_trade_duration:.1f} steps")

            return sharpe  # Return Sharpe ratio for validation

# Initialize MT5
if not mt5.initialize():
    logging.error("Failed to initialize MT5")
    exit()

# Load the saved LSTM model
LSTM_MODEL_PATH = 'best_lstm_model.pth'
input_size = 5  # Number of input features (e.g., open, high, low, close, volume)
lstm_model = LSTMTradingModel(LSTM_MODEL_PATH, input_size=input_size)
logging.info("LSTM model loaded successfully.")

# Load the saved RL model
RL_MODEL_PATH = './rl_best_models/best_model'
rl_model = PPO.load(RL_MODEL_PATH)
logging.info("RL model loaded successfully.")

# Fetch historical data
SYMBOL = "EURUSD"
TIMEFRAME = mt5.TIMEFRAME_H1
NUM_BARS = 1000
historical_data = fetch_historical_data(SYMBOL, TIMEFRAME, NUM_BARS)

# Debug: Print historical data columns
logging.info("Historical data columns:")
logging.info(historical_data.columns.tolist())

# Fetch live data
live_data = fetch_live_data(SYMBOL, TIMEFRAME, NUM_BARS)

# Debug: Print live data columns
logging.info("Live data columns:")
logging.info(live_data.columns.tolist())

# Merge historical and live data
combined_data = merge_live_with_historical(historical_data, live_data)

# Debug: Print combined data columns
logging.info("Combined data columns:")
logging.info(combined_data.columns.tolist())

# Calculate technical indicators
combined_data = calculate_ema(combined_data)
combined_data = calculate_rsi(combined_data)
combined_data = calculate_macd(combined_data)
combined_data = calculate_bollinger_bands(combined_data)
combined_data = calculate_ichimoku_cloud(combined_data)
combined_data = calculate_fibonacci_retracement(combined_data)
combined_data = calculate_atr(combined_data)
combined_data = calculate_vwap(combined_data)
combined_data = calculate_stochastic_oscillator(combined_data)
combined_data = calculate_parabolic_sar(combined_data)
combined_data = calculate_dmi(combined_data)
combined_data = calculate_cci(combined_data)
combined_data = calculate_donchian_channels(combined_data)

# Calculate Supertrend with period=10 and multiplier=3
period = 10
multiplier = 3
combined_data = calculate_supertrend(combined_data, period, multiplier)

# Debug: Print Supertrend columns
logging.info("Supertrend columns after calculation:")
logging.info(combined_data.columns.tolist())

# Check if the Supertrend column exists
supertrend_column = 'SUPERT_10_3.0'  # Use the correct column name
if supertrend_column not in combined_data.columns:
    raise ValueError(f"Supertrend column '{supertrend_column}' not found in DataFrame.")

# Debug: Print Supertrend column values
logging.info("Supertrend column values:")
logging.info(combined_data[supertrend_column].head())

# Optional: Rename the Supertrend column to 'supertrend' for consistency
combined_data = combined_data.rename(columns={supertrend_column: 'supertrend'})

# Debug: Print final DataFrame columns
logging.info("Final DataFrame columns after renaming:")
logging.info(combined_data.columns.tolist())

# Calculate SMC features
combined_data = detect_consolidation(combined_data)

# Debug: Check if 'consolidation' column exists
if 'consolidation' not in combined_data.columns:
    logging.warning("Column 'consolidation' not found after detect_consolidation. Adding placeholder column.")
    combined_data['consolidation'] = 0  # Add a placeholder column with default value 0

# Debug: Print columns after calculating consolidation
logging.info("Columns after calculating consolidation:")
logging.info(combined_data.columns.tolist())

# Continue with other SMC features
combined_data = detect_liquidity_zones(combined_data)
combined_data = detect_institutional_footprints(combined_data)
combined_data = detect_order_blocks(combined_data)
combined_data = detect_imbalances(combined_data)

# Debug: Print final DataFrame columns
logging.info("Final DataFrame columns:")
logging.info(combined_data.columns.tolist())

# Preprocess data for LSTM
lookback = 60
features = ['open', 'high', 'low', 'close', 'volume']  # Adjust features as needed

# Define the target variable (e.g., 'close' prices)
target = 'close'
y = combined_data[target].values[lookback:]  # Exclude the first `lookback` rows

# Preprocess the features
X, scaler = lstm_model.preprocess_data(combined_data, lookback, features, for_training=False)

# Fit the target_scaler on the target variable
target_scaler = MinMaxScaler()
y_scaled = target_scaler.fit_transform(y.reshape(-1, 1))  # Reshape y to 2D array

# Predict future prices
future_steps = 10
future_prices = lstm_model.predict_future_prices(X, future_steps, target_scaler)  # Pass target_scaler here
logging.info(f"Predicted future prices: {future_prices}")

# Extend `lstm_predictions` to match the length of `combined_data`
lstm_predictions_extended = np.zeros(len(combined_data))
lstm_predictions_extended[-future_steps:] = future_prices  # Fill the last `future_steps` with predictions
lstm_predictions_extended[:len(lstm_predictions_extended) - future_steps] = future_prices[0]  # Pad with the first predicted value

# Calculate On-Balance Volume (OBV)
combined_data = lstm_model.calculate_obv(combined_data)

# Test RL model
sharpe_ratio = test_rl_model(rl_model, combined_data, lstm_predictions_extended)
logging.info(f"RL Model Sharpe Ratio: {sharpe_ratio}")

# Shutdown MT5
mt5.shutdown()
logging.info("MT5 shutdown successfully.")