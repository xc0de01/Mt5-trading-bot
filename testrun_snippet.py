# # import pandas as pd
# # import numpy as np
# # import torch
# # from sklearn.preprocessing import MinMaxScaler
# # from models.lstm_model import LSTMTradingModel
# # from strategies.risk_management import RiskManagement
# # from mt5_connection import initialize_mt5, shutdown_mt5
# #
# # # Set up logging
# # import logging
# # logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# #
# # # Generate sample OHLC data
# # def generate_sample_data(num_points: int = 100) -> pd.DataFrame:
# #     """
# #     Generate sample OHLC data for testing.
# #     """
# #     np.random.seed(42)  # For reproducibility
# #     dates = pd.date_range(start="2023-01-01", periods=num_points, freq='D')
# #     open_prices = np.cumsum(np.random.randn(num_points)) + 100
# #     high_prices = open_prices + np.abs(np.random.randn(num_points)) * 2
# #     low_prices = open_prices - np.abs(np.random.randn(num_points)) * 2
# #     close_prices = open_prices + np.random.randn(num_points)  # Fixed: Removed extra parenthesis
# #
# #     data = {
# #         'timestamp': dates,
# #         'open': open_prices,
# #         'high': high_prices,
# #         'low': low_prices,
# #         'close': close_prices,
# #     }
# #     return pd.DataFrame(data)
# #
# # # Preprocess data function
# # def preprocess_data(df, lookback: int = 60):
# #     """
# #     Preprocess data for the LSTM model.
# #     """
# #     # Extract the 'close' column as the target variable
# #     target = df['close'].values.reshape(-1, 1)
# #
# #     # Scale the target variable
# #     target_scaler = MinMaxScaler(feature_range=(0, 1))
# #     target_scaled = target_scaler.fit_transform(target)
# #
# #     # Create input features (X) and target (y)
# #     X, y = [], []
# #     for i in range(lookback, len(df)):
# #         X.append(df.iloc[i - lookback:i].drop(columns=['timestamp', 'close']).values)
# #         y.append(target_scaled[i, 0])
# #
# #     # Convert to numpy arrays
# #     X = np.array(X)
# #     y = np.array(y)
# #
# #     # Scale the input features
# #     scaler = MinMaxScaler(feature_range=(0, 1))
# #     X = np.array([scaler.fit_transform(x) for x in X])
# #
# #     return X, y, scaler, target_scaler
# #
# # # Initialize the trading bot
# # def initialize_bot():
# #     """
# #     Initialize the trading bot with sample parameters.
# #     """
# #     # Define model parameters
# #     input_size = 19  # Number of input features
# #     hidden_size = 50  # Number of hidden units
# #     num_layers = 2    # Number of LSTM layers
# #     output_size = 1   # Output size (1 for regression)
# #
# #     # Initialize the LSTM model
# #     lstm_model = LSTMTradingModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, output_size=output_size)
# #
# #     # Load the saved model weights
# #     lstm_model.load_state_dict(torch.load("best_lstm_model.pth"))
# #     lstm_model.eval()  # Set the model to evaluation mode
# #
# #     # Move the model to the appropriate device (CPU or GPU)
# #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     lstm_model.to(device)
# #
# #     # Initialize risk management
# #     risk_manager = RiskManagement(account_balance=10000, risk_per_trade=0.01)
# #
# #     return lstm_model, risk_manager, device
# #
# # # Simulate the trading bot
# # def simulate_trading_bot():
# #     """
# #     Simulate the trading bot's workflow.
# #     """
# #     # Generate sample data
# #     data = generate_sample_data(num_points=1000)
# #     print("Sample Data:")
# #     print(data.head())
# #
# #     # Preprocess the data
# #     X, y, scaler, target_scaler = preprocess_data(data, lookback=60)
# #     print(f"Preprocessed Data - X shape: {X.shape}, y shape: {y.shape}")
# #
# #     # Initialize the bot
# #     lstm_model, risk_manager, device = initialize_bot()
# #
# #     # Simulate predictions and trades
# #     for i in range(len(X)):
# #         # Get the current sequence
# #         sequence = torch.tensor(X[i], dtype=torch.float32).unsqueeze(0).to(device)
# #
# #         # Make a prediction
# #         with torch.no_grad():
# #             predicted_price = lstm_model(sequence).cpu().numpy()
# #
# #         # Inverse transform the prediction
# #         predicted_price_original = target_scaler.inverse_transform(predicted_price.reshape(-1, 1))[0, 0]
# #
# #         # Get the actual price
# #         actual_price = target_scaler.inverse_transform(y[i].reshape(-1, 1))[0, 0]
# #
# #         # Log the prediction
# #         logging.info(f"Step {i + 1}: Predicted Price = {predicted_price_original:.4f}, Actual Price = {actual_price:.4f}")
# #
# #         # Simulate a trade (buy/sell decision)
# #         if predicted_price_original > actual_price:  # Buy signal
# #             logging.info("Buy Signal: Executing Buy Trade")
# #         elif predicted_price_original < actual_price:  # Sell signal
# #             logging.info("Sell Signal: Executing Sell Trade")
# #         else:  # Hold
# #             logging.info("Hold Signal: No Trade Executed")
# #
# # # Run the simulation
# # if __name__ == "__main__":
# #     # Initialize MT5 connection (simulated)
# #     if not initialize_mt5({"login": 123456, "password": "your_password", "server": "demo"}):
# #         logging.error("Failed to initialize MT5. Exiting.")
# #     else:
# #         simulate_trading_bot()
# #         shutdown_mt5()
# #
# #
# #
# # # main.py
# # import pandas as pd
# # from patterns.chart_patterns.chart_patterns import ChartPatternDetector
# # import numpy as np
# #
# # # Sample data
# # data = {
# #     'timestamp': pd.date_range(start='2023-01-01', periods=100, freq='D'),
# #     'open': np.random.rand(100) * 100,
# #     'high': np.random.rand(100) * 100 + 10,
# #     'low': np.random.rand(100) * 100 - 10,
# #     'close': np.random.rand(100) * 100
# # }
# # df = pd.DataFrame(data)
# #
# # # Initialize the detector
# # detector = ChartPatternDetector(window=5)
# #
# # # Detect patterns
# # df = detector.detect_triangles(df)
# # df = detector.detect_head_and_shoulders(df)
# # df = detector.detect_flags(df)
# # df = detector.detect_order_blocks(df)
# # df = detector.detect_ict_ote(df)
# # df = detector.detect_fvg(df)
# #
# # # Display the DataFrame with detected patterns
# # print(df.head())
# #
#
# #
# # import MetaTrader5 as mt5
# # import logging
# #
# # # Configure logging
# # logging.basicConfig(level=logging.INFO)
# # logger = logging.getLogger(__name__)
# #
# # def fetch_live_data(symbol, timeframe, start_pos, count):
# #     try:
# #         rates = mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)
# #         if rates is None:
# #             logger.error(f"Failed to fetch live data for {symbol}")
# #         else:
# #             logger.info(f"Successfully fetched live data for {symbol}")
# #             return rates
# #     except Exception as e:
# #         logger.error(f"Error fetching live data for {symbol}: {e}")
# #     return None
# #
# # # Initialize MT5 connection
# # if not mt5.initialize():
# #     logger.error("Initialize() failed")
# #     mt5.shutdown()
# # else:
# #     logger.info("MT5 initialized successfully")
# #
# # # Fetch live data for EURUSD and GBPUSD
# # symbols = ["EURUSD", "GBPUSD"]
# # timeframe = mt5.TIMEFRAME_M1
# # start_pos = 0
# # count = 10
# #
# # for symbol in symbols:
# #     fetch_live_data(symbol, timeframe, start_pos, count)
# #
# # # Shutdown MT5 connection
# # mt5.shutdown()
# # logger.info("MT5 connection closed.")
#
#
#
import MetaTrader5 as mt5
# import pandas as pd
# import numpy as np
# import logging
# import time
#
# # Set up logging
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
#
# def fetch_live_data(symbol, timeframe, start_pos=0, count=10, max_retries=3, delay=2):
#     """
#     Fetch live data with retry mechanism.
#
#     :param symbol: Trading symbol (e.g., EURUSD).
#     :param timeframe: Chart timeframe (e.g., M1).
#     :param start_pos: Starting position for data fetch.
#     :param count: Number of candles to fetch.
#     :param max_retries: Maximum number of retries.
#     :param delay: Delay between retries in seconds.
#     :return: DataFrame with live data or None if failed.
#     """
#     for attempt in range(max_retries):
#         try:
#             rates = mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)
#             if rates is not None:
#                 return pd.DataFrame(rates)
#             logging.warning(f"Attempt {attempt + 1} failed for {symbol}. Retrying in {delay} seconds...")
#         except Exception as e:
#             logging.error(f"Attempt {attempt + 1} failed for {symbol}: {e}")
#         time.sleep(delay)
#     logging.error(f"Failed to fetch live data for {symbol} after {max_retries} attempts.")
#     return None
#
# def initialize_mt5(account):
#     """
#     Initialize MT5 connection.
#
#     :param account: Dictionary with MT5 account credentials.
#     :return: True if successful, False otherwise.
#     """
#     if not mt5.initialize():
#         logging.error("Initialize() failed")
#         return False
#     logging.info("MT5 initialized successfully")
#     return True
#
# def shutdown_mt5():
#     """
#     Shutdown MT5 connection.
#     """
#     mt5.shutdown()
#     logging.info("MT5 connection closed.")
#
# def main():
#     # Example MT5 account credentials
#     mt5_account = {
#         "login": 123456,
#         "password": "your_password",
#         "server": "demo"
#     }
#
#     # Initialize MT5 connection
#     if not initialize_mt5(mt5_account):
#         return
#
#     try:
#         # Fetch live data for EURUSD and GBPUSD
#         symbols = ["EURUSD", "GBPUSD"]
#         timeframe = mt5.TIMEFRAME_M1
#         start_pos = 0
#         count = 10
#
#         for symbol in symbols:
#             live_data = fetch_live_data(symbol, timeframe, start_pos, count)
#             if live_data is not None:
#                 logging.info(f"Successfully fetched live data for {symbol}:")
#                 logging.info(live_data)
#             else:
#                 logging.error(f"Failed to fetch live data for {symbol}")
#
#     except Exception as e:
#         logging.error(f"An error occurred: {e}")
#     finally:
#         # Shutdown MT5 connection
#         shutdown_mt5()
#
# if __name__ == "__main__":
#     main()
# import MetaTrader5 as mt5
# import pandas as pd
#
# # Initialize MT5
# if not mt5.initialize():
#     print("Failed to initialize MT5.")
# else:
#     print("MT5 initialized successfully.")
#
# # Fetch historical data
# timeframe = mt5.TIMEFRAME_H1
# rates = mt5.copy_rates_from_pos("EURUSD", timeframe, 0, 1000)
# if rates is None:
#     print("Failed to fetch historical data.")
# else:
#     df = pd.DataFrame(rates)
#     df['time'] = pd.to_datetime(df['time'], unit='s')
#     df.set_index('time', inplace=True)
#     print(df.head())
#
# # Shutdown MT5
# mt5.shutdown()
# import MetaTrader5 as mt5
#
#
# def fetch_historical_data(symbol, timeframe, lookback):
#     # Initialize MT5
#     if not mt5.initialize():
#         raise ValueError("Failed to initialize MT5.")
#
#     # Check if the symbol exists
#     symbol_info = mt5.symbol_info(symbol)
#     if symbol_info is None:
#         mt5.shutdown()
#         raise ValueError(f"Symbol {symbol} not found in MT5.")
#
#     # Fetch historical data
#     rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, lookback)
#     if rates is None:
#         mt5.shutdown()
#         raise ValueError(f"Failed to fetch historical data for {symbol}. Error code: {mt5.last_error()}")
#
#     mt5.shutdown()
#     return rates
#
#
# def train_and_test_rl(symbol, timeframe, lookback):
#     try:
#         data = fetch_historical_data(symbol, timeframe, lookback)
#         print("Historical data fetched successfully.")
#         # Proceed with training and testing...
#     except ValueError as e:
#         print(e)
#
#
# # Test the function
# train_and_test_rl(symbol="EURUSD", timeframe=mt5.TIMEFRAME_H1, lookback=1000)
#


import MetaTrader5 as mt5

# Initialize MT5
if not mt5.initialize():
    print("Failed to initialize MT5. Make sure the MT5 terminal is running.")
    exit()

# Fetch all available symbols
symbols = mt5.symbols_get()

# Check if symbols were retrieved
if symbols is None:
    print("No symbols found. Check your MT5 terminal or broker connection.")
else:
    print(f"Total symbols available: {len(symbols)}")
    print("List of symbols:")
    for symbol in symbols:
        print(symbol.name)

# Shutdown MT5 connection
mt5.shutdown()