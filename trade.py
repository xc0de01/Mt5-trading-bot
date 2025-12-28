import os
import time
import json
import numpy as np
import pandas as pd
import torch
from models.lstm_model import LSTMTradingModel
from stable_baselines3 import PPO
import MetaTrader5 as mt5
from mt5_connection import initialize_mt5, shutdown_mt5
from data_fetcher import fetch_historical_data, fetch_live_data, merge_live_with_historical
from indicators.indicators import (
    calculate_ema, calculate_rsi, calculate_macd, calculate_bollinger_bands,
    calculate_ichimoku_cloud, calculate_fibonacci_retracement, calculate_atr,
    calculate_vwap, calculate_stochastic_oscillator, calculate_parabolic_sar,
    calculate_dmi, calculate_cci, calculate_donchian_channels,
    calculate_supertrend, calculate_keltner_channels
)
from strategies.smc import (
    detect_liquidity_zones, detect_institutional_footprints,
    detect_order_blocks, detect_imbalances
)
from strategies.support_resistance import (
    calculate_pivot_points, calculate_recent_highs_lows
)
import logging
from sklearn.preprocessing import MinMaxScaler


class LiveTrader:
    def __init__(self):
        self.config = self.load_config()
        if not self.config:
            raise ValueError("Failed to load configuration")

        # Validate configuration
        self.validate_config()

        # Model paths
        model_folder = "models"  # Name of the subfolder containing the model file
        model_filename = "best_lstm_model.pth"
        self.lstm_model_path = os.path.join(model_folder, model_filename)  # Renamed to lstm_model_path
        self.rl_model_path = "rl_best_models/best_model"

        # Debug: Print the model file path
        logging.info(f"Looking for LSTM model file at: {os.path.abspath(self.lstm_model_path)}")
        logging.info(f"Looking for RL model file at: {os.path.abspath(self.rl_model_path)}")

        # Check if the model files exist
        if not os.path.exists(self.lstm_model_path):
            logging.error(f"LSTM model file '{self.lstm_model_path}' not found. Train the model first.")
            exit()
        if not os.path.exists(self.rl_model_path):
            logging.error(f"RL model file '{self.rl_model_path}' not found. Train the model first.")
            exit()

        # Initialize settings from config
        self.symbols = self.config['bot_settings'].get('symbols', ['EURUSD'])
        self.timeframe = self._parse_timeframe(self.config['bot_settings'].get('timeframe', 'H1'))
        self.risk_percent = self.config['bot_settings'].get('risk_percent', 1.0)
        self.stop_loss_pips = self.config['bot_settings'].get('stop_loss_pips', 20)
        self.take_profit_pips = self.config['bot_settings'].get('take_profit_pips', 40)
        self.features = self.config['bot_settings'].get('features', ['open', 'high', 'low', 'close'])
        self.lookback = self.config['bot_settings'].get('lookback_period', 60)  # Updated to match config

        # Initialize logging
        log_level = self.config['bot_settings'].get('log_level', 'INFO')
        logging.basicConfig(level=getattr(logging, log_level),
                            format='%(asctime)s - %(levelname)s - %(message)s')

        # Load models and scalers
        self.models = self.load_models()
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

        # Initialize position tracking
        self.current_positions = {symbol: 0 for symbol in self.symbols}
        self.position_opening_prices = {symbol: 0.0 for symbol in self.symbols}
        self.position_holding_times = {symbol: 0 for symbol in self.symbols}
        self.initial_balance = 0.0
        self.volatility_factor = 1.0
        self.stop_loss = None

    def validate_config(self):
        """Validate the configuration file."""
        required_keys = ['mt5_account', 'bot_settings', 'lstm_settings']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required configuration section: {key}")

    def _parse_timeframe(self, timeframe_str: str) -> int:
        """Convert timeframe string to MT5 constant"""
        timeframe_map = {
            'M1': mt5.TIMEFRAME_M1,
            'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15,
            'M30': mt5.TIMEFRAME_M30,
            'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4,
            'D1': mt5.TIMEFRAME_D1,
            'W1': mt5.TIMEFRAME_W1,
            'MN1': mt5.TIMEFRAME_MN1
        }
        return timeframe_map.get(timeframe_str.upper(), mt5.TIMEFRAME_H1)

    def load_config(self):
        """Load configurations from config.json"""
        try:
            with open("config.json", "r") as f:
                config = json.load(f)
                return config
        except FileNotFoundError:
            logging.error("config.json not found. Please create the file.")
            return None
        except json.JSONDecodeError:
            logging.error("Invalid config.json. Please check the file format.")
            return None

    def load_models(self):
        """Load trained models"""
        try:
            # Use input_size from config if available, otherwise calculate from features
            input_size = self.config['lstm_settings'].get('input_size', len(self.features))

            models = {
                'lstm': LSTMTradingModel(
                    model_path=self.lstm_model_path,  # Now using lstm_model_path
                    input_size=input_size,
                    hidden_size=self.config['lstm_settings'].get('hidden_size', 50),
                    num_layers=self.config['lstm_settings'].get('num_layers', 2),
                    output_size=self.config['lstm_settings'].get('output_size', 1),
                    dropout=self.config['lstm_settings'].get('dropout', 0.2)
                ),
                'rl': PPO.load(self.rl_model_path)
            }
            logging.info("Models loaded successfully")
            return models
        except Exception as e:
            logging.error(f"Error loading models: {e}")
            raise

    def get_market_state(self, data, lstm_price):
        """
        Generate a state vector for the RL model.

        :param data: Historical and live data for the symbol.
        :param lstm_price: Predicted price from the LSTM model.
        :return: State vector as a numpy array.
        """
        # Example: Use technical indicators and LSTM prediction as state features
        state = np.array([
            data['close'].iloc[-1],  # Current price
            lstm_price,               # LSTM predicted price
            calculate_rsi(data),      # RSI indicator
            calculate_macd(data),     # MACD indicator
            # Add more features as needed
        ])
        return state

    def execute_trade(self, symbol: str, action: int, current_price: float):
        """
        Execute a trade based on the action (0 = Hold, 1 = Buy, 2 = Sell).

        :param symbol: Trading symbol (e.g., EURUSD).
        :param action: Trade action (0 = Hold, 1 = Buy, 2 = Sell).
        :param current_price: Current price of the symbol.
        """
        if action == 0:  # Hold
            return

        # Calculate position size based on risk management
        position_size = self.calculate_position_size(current_price)

        # Execute trade
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": position_size,
            "type": mt5.ORDER_TYPE_BUY if action == 1 else mt5.ORDER_TYPE_SELL,
            "price": current_price,
            "sl": self.stop_loss,
            "tp": self.take_profit_pips,
            "deviation": 10,
            "magic": 234000,
            "comment": "Python script open",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logging.error(f"Failed to execute trade: {result.comment}")
        else:
            logging.info(f"Trade executed successfully: {result}")
            self.current_positions[symbol] = position_size if action == 1 else -position_size

    def close_position(self, symbol: str, current_price: float):
        """
        Close an open position for the given symbol.

        :param symbol: Trading symbol (e.g., EURUSD).
        :param current_price: Current price of the symbol.
        """
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": self.current_positions[symbol],
            "type": mt5.ORDER_TYPE_SELL if self.current_positions[symbol] > 0 else mt5.ORDER_TYPE_BUY,
            "price": current_price,
            "deviation": 10,
            "magic": 234000,
            "comment": "Python script close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logging.error(f"Failed to close position: {result.comment}")
        else:
            logging.info(f"Position closed successfully: {result}")
            self.current_positions[symbol] = 0

    def calculate_position_size(self, current_price: float) -> float:
        """
        Calculate position size based on risk management.

        :param current_price: Current price of the symbol.
        :return: Position size in lots.
        """
        account_balance = mt5.account_info().balance
        risk_amount = account_balance * (self.risk_percent / 100)
        pip_value = 0.0001  # Adjust for JPY pairs if needed
        position_size = risk_amount / (self.stop_loss_pips * pip_value)

        # Ensure position size is within broker's limits
        min_lot_size = 0.01  # Example: Minimum lot size
        max_lot_size = 100.0  # Example: Maximum lot size
        position_size = max(min_lot_size, min(position_size, max_lot_size))

        return round(position_size, 2)

    def run(self):
        """Main trading loop"""
        if not initialize_mt5(self.config['mt5_account']):
            raise ConnectionError("Failed to connect to MT5")

        self.initial_balance = mt5.account_info().balance
        logging.info(f"Connected to MT5. Initial balance: {self.initial_balance}")

        # Initialize data for all symbols
        data = {}
        for symbol in self.symbols:
            data[symbol] = fetch_historical_data(symbol, self.timeframe, self.lookback + 100)  # Extra data for indicators
            if data[symbol] is None:
                logging.error(f"Failed to fetch historical data for {symbol}. Skipping...")
                continue

        while True:
            try:
                for symbol in self.symbols:
                    # Update market data
                    live_data = fetch_live_data(symbol, self.timeframe)
                    if live_data is None:
                        logging.error(f"Failed to fetch live data for {symbol}. Skipping...")
                        continue

                    data[symbol] = merge_live_with_historical(data[symbol], live_data)

                    if len(data[symbol]) < self.lookback:
                        logging.warning(f"Not enough data for {symbol}. Waiting for more data...")
                        continue

                    # Process data and get predictions
                    processed_data = self.preprocess_data(data[symbol])

                    # Get LSTM prediction
                    with torch.no_grad():
                        lstm_pred = self.models['lstm'](torch.FloatTensor(processed_data))
                    current_price = data[symbol].iloc[-1]['close']
                    lstm_price = lstm_pred.item()

                    # Get RL decision
                    state = self.get_market_state(data[symbol], lstm_price)
                    action, _ = self.models['rl'].predict(state, deterministic=True)

                    # Execute trade
                    self.execute_trade(symbol, action, current_price)

                    # Update position tracking
                    if self.current_positions[symbol] != 0:
                        self.position_holding_times[symbol] += 1
                        if self.position_holding_times[symbol] > 24:  # Max hold time of 24 periods
                            self.close_position(symbol, current_price)

                time.sleep(60)  # Check every minute

            except Exception as e:
                logging.error(f"Error in main loop: {e}")
                time.sleep(60)  # Wait before retrying


if __name__ == "__main__":
    trader = LiveTrader()
    try:
        trader.run()
    except KeyboardInterrupt:
        logging.info("Shutting down trader...")
    finally:
        shutdown_mt5()