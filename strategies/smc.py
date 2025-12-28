import numpy as np
import pandas as pd


def detect_liquidity_zones(data):
    """
    Detect liquidity zones (areas of high trading activity).

    :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
    :return: DataFrame with 'liquidity_zone_signal' column added.
    """
    # Liquidity zones are areas where price consolidates (small range)
    range_threshold = 0.005  # Adjust based on the symbol
    data['price_range'] = data['high'] - data['low']
    data['liquidity_zone_signal'] = np.where(data['price_range'] <= range_threshold, 1, 0)
    return data


def detect_institutional_footprints(data):
    """
    Detect institutional footprints (large volume spikes or price movements).

    :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
    :return: DataFrame with 'institutional_footprint_signal' column added.
    """
    # Institutional footprints are detected using large price movements
    price_change_threshold = 0.01  # Adjust based on the symbol
    data['price_change'] = data['close'].pct_change()
    data['institutional_footprint_signal'] = np.where(
        abs(data['price_change']) >= price_change_threshold, 1, 0
    )
    return data


def detect_order_blocks(data):
    """
    Detect order blocks in the given DataFrame.
    """
    # Ensure the DataFrame has the required columns
    required_columns = ['consolidation', 'close', 'high', 'low']
    if not all(col in data.columns for col in required_columns):
        raise ValueError(f"DataFrame must contain the following columns: {required_columns}")

    # Detect order blocks
    data['order_block'] = np.where(
        (data['consolidation'].shift(1) == 1) &
        ((data['close'] > data['high'].shift(1)) | (data['close'] < data['low'].shift(1))),
        1,  # Order block detected
        0   # No order block
    )

    return data


def detect_imbalances(data):
    """
    Detect price imbalances (Fair Value Gaps).

    :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
    :return: DataFrame with 'imbalance_signal' column added.
    """
    # Detect Fair Value Gaps (FVG)
    data['imbalance_signal'] = np.where(
        (data['high'].shift(1) < data['low']), 1, 0
    )
    return data


def detect_ict_ote(data):
    """
    Detect ICT Optimal Trade Entry (OTE) zones.

    :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
    :return: DataFrame with 'ict_ote_signal' column added.
    """
    # Calculate Fibonacci retracement levels
    data['high_roll'] = data['high'].rolling(window=5).max()
    data['low_roll'] = data['low'].rolling(window=5).min()
    data['ote_zone'] = data['low_roll'] + 0.618 * (data['high_roll'] - data['low_roll'])

    # Detect if price is in the OTE zone
    data['ict_ote_signal'] = np.where(
        (data['close'] >= data['ote_zone'] * 0.99) &  # Allow 1% tolerance
        (data['close'] <= data['ote_zone'] * 1.01), 1, 0
    )
    return data


def detect_fvg(data):
    """
    Detect ICT Fair Value Gap (FVG).

    :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
    :return: DataFrame with 'fvg_signal' column added.
    """
    # Detect FVG
    data['fvg_signal'] = np.where(
        (data['high'].shift(1) < data['low']), 1, 0
    )
    return data


def detect_consolidation(data, threshold=0.01):
    """
    Detect consolidation phases in the given DataFrame.
    """
    # Calculate the price range (high - low)
    data['price_range'] = data['high'] - data['low']

    # Define consolidation as periods where the price range is below a threshold
    data['consolidation'] = np.where(data['price_range'] < threshold, 1, 0)

    return data