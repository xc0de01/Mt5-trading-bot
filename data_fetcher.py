import MetaTrader5 as mt5
import pandas as pd
import logging
import pytz

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define timezone for Nigeria (Africa/Lagos)
LOCAL_TZ = pytz.timezone('Africa/Lagos')  # Updated to Nigeria timezone

def convert_to_local_time(df, column='time'):
    """
    Convert UTC timestamps to the local timezone (Africa/Lagos).

    :param df: DataFrame containing the data
    :param column: Name of the timestamp column (default: 'time')
    :return: DataFrame with timestamps converted to local timezone
    """
    try:
        # Convert to datetime and localize to UTC
        df[column] = pd.to_datetime(df[column], unit='s').dt.tz_localize('UTC')

        # Convert to Nigeria timezone (Africa/Lagos)
        df[column] = df[column].dt.tz_convert(LOCAL_TZ)

        # Set the timestamp column as the index
        df.set_index(column, inplace=True)

        return df
    except Exception as e:
        logging.error(f"Error converting timestamps to local time: {e}")
        return df

def fetch_historical_data(symbol, timeframe, num_bars):
    """
    Fetch historical market data for a given symbol and timeframe.

    :param symbol: The trading symbol (e.g., "EURUSD")
    :param timeframe: The timeframe (e.g., mt5.TIMEFRAME_H1 for 1 hour)
    :param num_bars: Number of bars to fetch
    :return: DataFrame with historical data
    """
    # Validate timeframe
    if timeframe not in [mt5.TIMEFRAME_M1, mt5.TIMEFRAME_H1, mt5.TIMEFRAME_D1]:
        logging.error(f"Invalid timeframe: {timeframe}")
        return pd.DataFrame()

    # Fetch historical data
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
    if rates is None:
        logging.error(f"Failed to fetch data for {symbol}, error code = {mt5.last_error()}")
        return pd.DataFrame()

    # Convert to DataFrame and adjust time
    df = pd.DataFrame(rates)
    df = convert_to_local_time(df)

    logging.info(f"Fetched {len(df)} rows of historical data for {symbol}.")
    return df

def fetch_live_data(symbol, timeframe, num_bars=100):
    """
    Fetch live market data for a given symbol and timeframe.
    """
    try:
        # Ensure the symbol is selected in MT5
        if not mt5.symbol_select(symbol, True):
            logging.error(f"Symbol {symbol} not found or not enabled.")
            return pd.DataFrame()  # Return empty DataFrame instead of None

        # Fetch live data
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
        if rates is None:
            logging.error(f"Failed to fetch data for {symbol}, error code = {mt5.last_error()}")
            return pd.DataFrame()  # Return empty DataFrame instead of None

        # Convert to DataFrame and adjust time
        df = pd.DataFrame(rates)
        df = convert_to_local_time(df)

        logging.info(f"Fetched {len(df)} rows of live data for {symbol}.")
        return df

    except Exception as e:
        logging.error(f"Error fetching live data for {symbol}: {e}")
        return pd.DataFrame()  # Return empty DataFrame instead of None

def merge_live_with_historical(historical_data, live_data):
    """
    Merge live data into historical data, ensuring no duplicates or misaligned timestamps.

    :param historical_data: DataFrame of historical data
    :param live_data: DataFrame of live data
    :return: Updated DataFrame with live data merged
    """
    if live_data is None or live_data.empty:
        logging.warning("Live data is empty. Historical data unchanged.")
        return historical_data

    # Ensure both DataFrames have the same index type (Timestamp)
    if not isinstance(historical_data.index, pd.DatetimeIndex):
        historical_data.index = pd.to_datetime(historical_data.index)
    if not isinstance(live_data.index, pd.DatetimeIndex):
        live_data.index = pd.to_datetime(live_data.index)

    # Combine the data
    combined_data = pd.concat([historical_data, live_data])

    # Remove duplicates (if any)
    combined_data = combined_data[~combined_data.index.duplicated(keep='last')]

    # Sort by index (time)
    combined_data.sort_index(inplace=True)

    logging.info(f"Historical data updated with live data. Total rows: {len(combined_data)}.")
    return combined_data