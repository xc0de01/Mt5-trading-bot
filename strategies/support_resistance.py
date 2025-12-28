# strategies\support_resistance.py
import numpy as np
import pandas as pd
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def calculate_pivot_points(df):
    """
    Calculate pivot points and support/resistance levels.
    """
    df['pivot'] = (df['high'] + df['low'] + df['close']) / 3
    df['s1'] = (2 * df['pivot']) - df['high']
    df['s2'] = df['pivot'] - (df['high'] - df['low'])
    df['r1'] = (2 * df['pivot']) - df['low']
    df['r2'] = df['pivot'] + (df['high'] - df['low'])
    logging.info("Pivot points and support/resistance levels calculated.")
    return df

def calculate_recent_highs_lows(df, window=20):
    """
    Calculate recent highs and lows.
    """
    df['recent_high'] = df['high'].rolling(window=window).max()
    df['recent_low'] = df['low'].rolling(window=window).min()
    logging.info("Recent highs and lows calculated.")
    return df