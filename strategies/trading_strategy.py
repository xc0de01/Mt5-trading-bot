import sys
import os
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import logging
import time
from typing import Optional, Dict, Any
from models.lstm_model import LSTMTradingModel
from stable_baselines3 import PPO
from data_fetcher import fetch_live_data, fetch_historical_data
from strategies.risk_management import RiskManagement
from mt5_connection import initialize_mt5, shutdown_mt5
from strategies.smc import (
    detect_liquidity_zones,
    detect_institutional_footprints,
    detect_order_blocks,
    detect_imbalances,
    detect_ict_ote,
    detect_fvg,
)
from strategies.support_resistance import calculate_pivot_points, calculate_recent_highs_lows
from patterns.chart_patterns.chart_patterns import ChartPatternDetector
from patterns.candlesticks.candlestick import CandlestickPatternDetector

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class TradingBot:
    """
    Main trading bot that integrates trading strategies, risk management, and trade execution.
    """

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        risk_per_trade: float,
        stop_loss_pips: float,
        take_profit_pips: float,
        mt5_account: Dict[str, Any],
        trailing_stop_pips: Optional[float] = None,
        partial_close_pips: Optional[float] = None,
    ):
        """
        Initialize the trading bot.

        :param symbol: Trading symbol (e.g., EURUSD).
        :param timeframe: Chart timeframe (e.g., M1).
        :param risk_per_trade: Risk percentage per trade (e.g., 0.01 for 1%).
        :param stop_loss_pips: Stop-loss in pips.
        :param take_profit_pips: Take-profit in pips.
        :param mt5_account: MT5 account credentials.
        :param trailing_stop_pips: Trailing stop-loss in pips (optional).
        :param partial_close_pips: Partial close profit target in pips (optional).
        """
        self.symbol = symbol
        self.timeframe = timeframe
        self.risk_per_trade = risk_per_trade
        self.stop_loss_pips = stop_loss_pips
        self.take_profit_pips = take_profit_pips
        self.mt5_account = mt5_account
        self.trailing_stop_pips = trailing_stop_pips
        self.partial_close_pips = partial_close_pips
        self.risk_manager = RiskManagement(account_balance=10000, risk_per_trade=risk_per_trade)

        # Initialize detectors
        self.chart_pattern_detector = ChartPatternDetector(window=5)
        self.candlestick_detector = CandlestickPatternDetector()

        # Load saved models
        self.lstm_model = LSTMTradingModel("best_lstm_model.keras")
        self.rl_model = PPO.load("trading_rl_model.zip")
        logging.info(f"Loaded LSTM and RL models for {self.symbol}.")

        # Performance metrics
        self.win_rate = 0.0
        self.profit_factor = 0.0
        self.drawdown = 0.0

    def calculate_pip_value(self) -> float:
        """
        Calculate the value of one pip for the symbol.
        """
        return 0.01 if "JPY" in self.symbol else 0.0001

    def execute_trade(self, action: int, entry_price: float, data: pd.DataFrame) -> None:
        """
        Execute a trade with dynamic risk management.

        :param action: Trade action (1 = Buy, 2 = Sell, 0 = Hold).
        :param entry_price: Entry price of the trade.
        :param data: DataFrame with market data for dynamic stop-loss calculation.
        """
        pip_value = self.calculate_pip_value()

        # Adjust stop-loss dynamically
        stop_loss = (
            self.risk_manager.adjust_stop_loss_based_on_order_blocks(data, entry_price) or
            self.risk_manager.adjust_stop_loss_based_on_support_resistance(data, entry_price) or
            self.risk_manager.adjust_stop_loss_based_on_ict_ote(data, entry_price) or
            (entry_price - (self.stop_loss_pips * pip_value))  # Default stop-loss
        )

        # Calculate position size
        position_size = self.risk_manager.calculate_position_size(entry_price, stop_loss)

        if action == 1:  # Buy
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(self.symbol).ask
        elif action == 2:  # Sell
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(self.symbol).bid
        else:  # Hold
            return

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position_size,
            "type": order_type,
            "price": price,
            "sl": stop_loss,
            "tp": entry_price + (self.take_profit_pips * pip_value) if action == 1 else entry_price - (self.take_profit_pips * pip_value),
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
            self.update_performance_metrics(result)

    def update_performance_metrics(self, result: Any) -> None:
        """
        Update performance metrics based on trade results.
        """
        # Placeholder for performance tracking logic
        pass

    def run(self) -> None:
        """
        Main trading loop for the automated trading bot.
        """
        if not self.mt5_account:
            logging.error("MT5 account credentials are missing.")
            return

        # Initialize MT5 connection
        if not initialize_mt5(self.mt5_account):
            logging.error("Failed to initialize MT5. Exiting.")
            return

        try:
            while True:
                # Fetch live data
                live_data = fetch_live_data(self.symbol, self.timeframe)
                if live_data is None or live_data.empty:
                    logging.warning(f"Failed to fetch live data for {self.symbol}. Retrying...")
                    time.sleep(60)
                    continue

                # Preprocess data for LSTM
                X, _, scaler, target_scaler = lstm_model.preprocess_data(live_data)

                # Generate LSTM predictions
                lstm_predictions = self.lstm_model.predict(X)
                lstm_predictions = target_scaler.inverse_transform(lstm_predictions.reshape(-1, 1)).flatten()

                # Detect SMC patterns
                live_data = detect_liquidity_zones(live_data)
                live_data = detect_institutional_footprints(live_data)
                live_data = detect_order_blocks(live_data)
                live_data = detect_imbalances(live_data)
                live_data = detect_ict_ote(live_data)
                live_data = detect_fvg(live_data)

                # Calculate support/resistance levels
                live_data = calculate_pivot_points(live_data)
                live_data = calculate_recent_highs_lows(live_data)

                # Detect chart patterns
                live_data = self.chart_pattern_detector.detect_triangles(live_data)
                live_data = self.chart_pattern_detector.detect_head_and_shoulders(live_data)

                # Detect candlestick patterns
                live_data = self.candlestick_detector.detect_doji(live_data)
                live_data = self.candlestick_detector.detect_engulfing(live_data)

                # Combine signals
                live_data = self.combine_signals(live_data)

                # Get the latest state for the RL model
                state = np.append(live_data.iloc[-1].values, lstm_predictions[-1])

                # Make a trading decision
                action, _ = self.rl_model.predict(state)

                # Execute the trade if combined signal is strong
                if live_data['combined_signal'].iloc[-1]:
                    entry_price = live_data['close'].iloc[-1]
                    self.execute_trade(action, entry_price, live_data)

                # Wait for the next candle (e.g., 1 minute for M1 timeframe)
                time.sleep(60)

        except Exception as e:
            logging.error(f"An error occurred: {e}")
        finally:
            # Shutdown MT5 connection
            shutdown_mt5()
            logging.info("MT5 connection closed and bot shutdown complete.")


if __name__ == "__main__":
    # Example MT5 account credentials
    mt5_account = {
        "login": 123456,
        "password": "your_password",
        "server": "demo"
    }

    # Initialize and run the trading bot
    bot = TradingBot(
        symbol="EURUSD",
        timeframe="M1",
        risk_per_trade=0.01,
        stop_loss_pips=20,
        take_profit_pips=40,
        mt5_account=mt5_account,
        trailing_stop_pips=10,  # Example trailing stop
        partial_close_pips=20,  # Example partial close
    )
    bot.run()