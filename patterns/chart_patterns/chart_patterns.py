import numpy as np
import pandas as pd


class ChartPatternDetector:
    """
    Detects classical chart patterns like Triangles, Head & Shoulders, Flags, Order Blocks, ICT OTE, FVG, and Candlestick Patterns.
    """
    def __init__(self, window=5, doji_threshold=0.01):
        """
        Initialize the Chart Pattern detector.

        :param window: Rolling window size for pattern detection.
        :param doji_threshold: Threshold for Doji detection (default: 0.01 or 1%).
        """
        self.window = window
        self.doji_threshold = doji_threshold

    def detect_triangles(self, df):
        """
        Detect Triangle chart patterns (Ascending, Descending, Symmetrical).

        :param df: DataFrame with historical data.
        :return: DataFrame with Triangle columns added.
        """
        print("Detecting triangles...")  # Debugging statement
        # Precompute rolling metrics
        rolling_high_max = df['high'].rolling(window=self.window).max()
        rolling_low_min = df['low'].rolling(window=self.window).min()

        # Ascending Triangle
        df['ascending_triangle'] = np.where(
            (rolling_high_max == df['high']) &
            (rolling_low_min > df['low'].shift(1)), 1, 0
        )

        # Descending Triangle
        df['descending_triangle'] = np.where(
            (rolling_low_min == df['low']) &
            (rolling_high_max < df['high'].shift(1)), 1, 0
        )

        # Symmetrical Triangle
        df['symmetrical_triangle'] = np.where(
            (rolling_high_max < df['high'].shift(1)) &
            (rolling_low_min > df['low'].shift(1)), 1, 0
        )
        print(f"Triangle signals detected - Ascending: {df['ascending_triangle'].sum()}, Descending: {df['descending_triangle'].sum()}, Symmetrical: {df['symmetrical_triangle'].sum()}")  # Debugging statement
        return df

    def detect_head_and_shoulders(self, df):
        """
        Detect Head & Shoulders chart pattern.

        :param df: DataFrame with historical data.
        :return: DataFrame with Head & Shoulders column added.
        """
        print("Detecting head and shoulders...")  # Debugging statement
        # Head & Shoulders pattern logic
        df['head_and_shoulders'] = np.where(
            (df['high'].shift(2) > df['high'].shift(1)) &  # Left shoulder
            (df['high'].shift(1) > df['high']) &          # Head
            (df['high'].shift(3) < df['high'].shift(2)), 1, 0  # Right shoulder
        )
        print(f"Head & Shoulders signals detected: {df['head_and_shoulders'].sum()}")  # Debugging statement
        return df

    def detect_flags(self, df):
        """
        Detect Flag chart patterns (Bullish and Bearish).

        :param df: DataFrame with historical data.
        :return: DataFrame with Flag columns added.
        """
        print("Detecting flags...")  # Debugging statement
        # Precompute rolling metrics
        rolling_high_max = df['high'].rolling(window=self.window).max()
        rolling_low_min = df['low'].rolling(window=self.window).min()

        # Bullish Flag
        df['bullish_flag'] = np.where(
            (rolling_high_max == df['high']) &
            (rolling_low_min > df['low'].shift(1)), 1, 0
        )

        # Bearish Flag
        df['bearish_flag'] = np.where(
            (rolling_low_min == df['low']) &
            (rolling_high_max < df['high'].shift(1)), 1, 0
        )

        # Combine all flag signals
        df['flag_signal'] = np.where(
            (df['bullish_flag'] == 1) |
            (df['bearish_flag'] == 1), 1, 0
        )
        print(f"Flag signals detected - Bullish: {df['bullish_flag'].sum()}, Bearish: {df['bearish_flag'].sum()}")  # Debugging statement
        return df

    def detect_order_blocks(self, df):
        """
        Detect Order Blocks in the price data.

        :param df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'order_block_signal' column added.
        """
        print("Detecting order blocks...")  # Debugging statement
        # Identify consolidation zones (small price range)
        consolidation_range = df['high'].rolling(window=5).max() - df['low'].rolling(window=5).min()
        consolidation_threshold = 0.005  # Adjust based on the symbol
        df['consolidation'] = np.where(consolidation_range <= consolidation_threshold, 1, 0)

        # Detect breakouts after consolidation
        df['order_block_signal'] = np.where(
            (df['consolidation'].shift(1) == 1) &
            ((df['close'] > df['high'].shift(1)) | (df['close'] < df['low'].shift(1))), 1, 0
        )
        print(f"Order Block signals detected: {df['order_block_signal'].sum()}")  # Debugging statement
        return df

    def detect_ict_ote(self, df):
        """
        Detect ICT Optimal Trade Entry (OTE) zones.

        :param df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'ict_ote_signal' column added.
        """
        print("Detecting ICT OTE zones...")  # Debugging statement
        # Calculate Fibonacci retracement levels
        df['high_roll'] = df['high'].rolling(window=5).max()
        df['low_roll'] = df['low'].rolling(window=5).min()
        df['ote_zone'] = df['low_roll'] + 0.618 * (df['high_roll'] - df['low_roll'])

        # Detect if price is in the OTE zone
        df['ict_ote_signal'] = np.where(
            (df['close'] >= df['ote_zone'] * 0.99) &  # Allow 1% tolerance
            (df['close'] <= df['ote_zone'] * 1.01), 1, 0
        )
        print(f"ICT OTE signals detected: {df['ict_ote_signal'].sum()}")  # Debugging statement
        return df

    def detect_fvg(self, df):
        """
        Detect ICT Fair Value Gap (FVG).

        :param df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'fvg_signal' column added.
        """
        print("Detecting FVG...")  # Debugging statement
        # Detect FVG
        df['fvg_signal'] = np.where(
            (df['high'].shift(1) < df['low']), 1, 0
        )
        print(f"FVG signals detected: {df['fvg_signal'].sum()}")  # Debugging statement
        return df

    def detect_doji(self, df):
        """
        Detect Doji candlestick pattern.

        :param df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'doji_signal' column added.
        """
        print("Detecting Doji patterns...")  # Debugging statement
        # Doji: Open and close are almost the same
        df['doji_signal'] = np.where(
            abs(df['open'] - df['close']) <= self.doji_threshold * (df['high'] - df['low']), 1, 0
        )
        print(f"Doji signals detected: {df['doji_signal'].sum()}")  # Debugging statement
        return df

    def detect_engulfing(self, df):
        """
        Detect Engulfing candlestick pattern.

        :param df: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'bullish_engulfing_signal' and 'bearish_engulfing_signal' columns added.
        """
        print("Detecting Engulfing patterns...")  # Debugging statement
        # Bullish Engulfing
        df['bullish_engulfing_signal'] = np.where(
            (df['close'] > df['open']) &
            (df['close'].shift(1) < df['open'].shift(1)) &
            (df['close'] > df['open'].shift(1)) &
            (df['open'] < df['close'].shift(1)), 1, 0
        )

        # Bearish Engulfing
        df['bearish_engulfing_signal'] = np.where(
            (df['close'] < df['open']) &
            (df['close'].shift(1) > df['open'].shift(1)) &
            (df['close'] < df['open'].shift(1)) &
            (df['open'] > df['close'].shift(1)), 1, 0
        )

        print(f"Engulfing signals detected - Bullish: {df['bullish_engulfing_signal'].sum()}, Bearish: {df['bearish_engulfing_signal'].sum()}")  # Debugging statement
        return df