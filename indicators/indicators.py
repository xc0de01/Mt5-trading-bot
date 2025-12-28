import pandas as pd
import pandas_ta as ta
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def calculate_ema(df, period=20):
    """
    Calculate Exponential Moving Average (EMA).
    """
    df['ema'] = ta.ema(df['close'], length=period)
    df['ema'] = df['ema'].fillna(0)  # Replace NaN values with 0
    return df

def calculate_rsi(df, period=14):
    """
    Calculate Relative Strength Index (RSI) and handle NaN values.
    """
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi'] = df['rsi'].fillna(50)  # Replace NaN values with 50 (neutral RSI)
    return df

def calculate_macd(df, fastperiod=12, slowperiod=26, signalperiod=9):
    """
    Calculate Moving Average Convergence Divergence (MACD).
    """
    macd = ta.macd(df['close'], fast=fastperiod, slow=slowperiod, signal=signalperiod)
    df['macd'] = macd[f'MACD_{fastperiod}_{slowperiod}_{signalperiod}']
    df['macd_signal'] = macd[f'MACDs_{fastperiod}_{slowperiod}_{signalperiod}']
    df['macd_hist'] = macd[f'MACDh_{fastperiod}_{slowperiod}_{signalperiod}']
    return df

def calculate_bollinger_bands(df, period=20, nbdevup=2, nbdevdn=2):
    """
    Calculate Bollinger Bands.
    """
    if len(df) < period:
        logging.warning(f"Not enough data for Bollinger Bands. Required: {period}, Available: {len(df)}")
        df['upper_band'] = np.nan
        df['middle_band'] = np.nan
        df['lower_band'] = np.nan
        return df

    bb = ta.bbands(df['close'], length=period, std=nbdevup)
    logging.info(f"Bollinger Bands output columns: {bb.columns}")  # Debugging

    # Use the correct column names
    upper_col = f'BBU_{period}_{nbdevup}.0'
    middle_col = f'BBM_{period}_{nbdevup}.0'
    lower_col = f'BBL_{period}_{nbdevup}.0'

    if bb.empty or upper_col not in bb.columns:
        logging.warning("Bollinger Bands calculation failed. Filling with NaN.")
        df['upper_band'] = np.nan
        df['middle_band'] = np.nan
        df['lower_band'] = np.nan
    else:
        df['upper_band'] = bb[upper_col]
        df['middle_band'] = bb[middle_col]
        df['lower_band'] = bb[lower_col]
    return df

def calculate_ichimoku_cloud(df):
    """
    Calculate Ichimoku Cloud components for the given DataFrame.
    """
    high_9 = df['high'].rolling(window=9).max()
    low_9 = df['low'].rolling(window=9).min()
    df['tenkan_sen'] = (high_9 + low_9) / 2

    high_26 = df['high'].rolling(window=26).max()
    low_26 = df['low'].rolling(window=26).min()
    df['kijun_sen'] = (high_26 + low_26) / 2

    df['senkou_span_a'] = ((df['tenkan_sen'] + df['kijun_sen']) / 2).shift(26)

    high_52 = df['high'].rolling(window=52).max()
    low_52 = df['low'].rolling(window=52).min()
    df['senkou_span_b'] = ((high_52 + low_52) / 2).shift(26)

    df['chikou_span'] = df['close'].shift(-26)

    return df

def calculate_fibonacci_retracement(df):
    """
    Calculate Fibonacci Retracement levels.
    """
    high = df['high'].max()
    low = df['low'].min()
    diff = high - low
    df['fib_23.6'] = high - diff * 0.236
    df['fib_38.2'] = high - diff * 0.382
    df['fib_50.0'] = high - diff * 0.5
    df['fib_61.8'] = high - diff * 0.618
    df['fib_78.6'] = high - diff * 0.786
    return df

def calculate_atr(df, period=14):
    """
    Calculate Average True Range (ATR).
    """
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=period)
    return df

def calculate_vwap(df):
    """
    Calculate Volume Weighted Average Price (VWAP).
    """
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (df['typical_price'] * df['tick_volume']).cumsum() / df['tick_volume'].cumsum()
    return df

def calculate_stochastic_oscillator(df, fastk_period=14, slowk_period=3, slowd_period=3):
    """
    Calculate Stochastic Oscillator.
    """
    stoch = ta.stoch(df['high'], df['low'], df['close'], fastk_period=fastk_period, slowk_period=slowk_period, slowd_period=slowd_period)
    df['slowk'] = stoch['STOCHk_14_3_3']
    df['slowd'] = stoch['STOCHd_14_3_3']
    return df

def calculate_parabolic_sar(df, acceleration=0.02, maximum=0.2):
    """
    Calculate Parabolic SAR for the given DataFrame.
    """
    psar_result = ta.psar(df['high'], df['low'], df['close'], acceleration=acceleration, maximum=maximum)
    df['sar'] = psar_result.iloc[:, 0]
    return df

def calculate_dmi(df, period=14):
    """
    Calculate Directional Movement Index (DMI) for the given DataFrame.
    """
    dmi_result = ta.adx(df['high'], df['low'], df['close'], length=period)
    df['adx'] = dmi_result[f'ADX_{period}']
    df['plus_di'] = dmi_result[f'DMP_{period}']
    df['minus_di'] = dmi_result[f'DMN_{period}']
    return df

def calculate_cci(df, period=14):
    """
    Calculate Commodity Channel Index (CCI).
    """
    df['cci'] = ta.cci(df['high'], df['low'], df['close'], length=period)
    return df

def calculate_donchian_channels(df, period=20):
    """
    Calculate Donchian Channels.
    """
    df['donchian_upper'] = df['high'].rolling(window=period).max()
    df['donchian_lower'] = df['low'].rolling(window=period).min()
    df['donchian_middle'] = (df['donchian_upper'] + df['donchian_lower']) / 2
    return df

def calculate_supertrend(df, period, multiplier):
    """
    Calculate Supertrend indicator.
    """
    supertrend = ta.supertrend(df['high'], df['low'], df['close'], length=period, multiplier=multiplier)
    logging.info(f"Supertrend columns: {supertrend.columns}")  # Debugging

    column_name = f'SUPERT_{period}_{multiplier}.0'
    if column_name in supertrend.columns:
        df[column_name] = supertrend[column_name]
        df['supertrend_direction'] = supertrend[f'SUPERTd_{period}_{multiplier}.0']  # Add direction
    else:
        logging.warning(f"Column '{column_name}' not found in supertrend DataFrame.")
        df[column_name] = np.nan  # Fallback for missing column

    return df

def calculate_keltner_channels(df, period=20, multiplier=2):
    """
    Calculate Keltner Channels.
    """
    # Calculate Keltner Channels using pandas_ta
    keltner = ta.kc(df['high'], df['low'], df['close'], length=period, scalar=multiplier)

    # Debugging: Print the columns returned by pandas_ta.kc
    print("Keltner Channels columns:", keltner.columns)

    # Define the expected column names (with .0 suffix)
    middle_col = f'KCLe_{period}_{multiplier}.0'  # Middle line (EMA)
    upper_col = f'KCBu_{period}_{multiplier}.0'   # Upper band
    lower_col = f'KCBe_{period}_{multiplier}.0'   # Lower band

    # Check if the columns exist in the keltner DataFrame
    if middle_col in keltner.columns and upper_col in keltner.columns and lower_col in keltner.columns:
        df['keltner_middle'] = keltner[middle_col]
        df['keltner_upper'] = keltner[upper_col]
        df['keltner_lower'] = keltner[lower_col]
    else:
        # Log an error if the columns are missing
        print(f"Error: One or more Keltner Channels columns not found. Available columns: {keltner.columns}")
        df['keltner_middle'] = np.nan  # Fallback for missing columns
        df['keltner_upper'] = np.nan
        df['keltner_lower'] = np.nan

    return df

def main():
    # Example: Create a sample DataFrame for testing
    data = {
        'date': pd.date_range(start='2023-01-01', periods=100, freq='D'),
        'open': np.random.uniform(100, 200, size=100),
        'high': np.random.uniform(200, 300, size=100),
        'low': np.random.uniform(50, 150, size=100),
        'close': np.random.uniform(100, 200, size=100),
        'volume': np.random.randint(1000, 10000, size=100)
    }
    combined_data = pd.DataFrame(data)

    # Set the date column as the index
    combined_data.set_index('date', inplace=True)

    # Calculate Supertrend
    period = 10
    multiplier = 3
    combined_data = calculate_supertrend(combined_data, period, multiplier)

    # Fill NaN values in the Supertrend column
    combined_data[f'SUPERT_{period}_{multiplier}.0'] = combined_data[f'SUPERT_{period}_{multiplier}.0'].fillna(0)

    # Print the DataFrame to verify the results
    print(combined_data.head())

if __name__ == "__main__":
    main()