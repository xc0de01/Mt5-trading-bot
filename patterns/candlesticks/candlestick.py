import numpy as np
import pandas as pd


class CandlestickPatternDetector:
    """
    Detects candlestick patterns like Doji and Engulfing.
    """
    def __init__(self, doji_threshold=0.01):
        """
        Initialize the Candlestick Pattern detector.

        :param doji_threshold: Threshold for Doji detection (default: 0.01 or 1%).
        """
        self.doji_threshold = doji_threshold

    def detect_doji(self, data):
        """
        Detect Doji candlestick pattern.

        :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'doji_signal' column added.
        """
        print("Detecting Doji patterns...")  # Debugging statement
        # Doji: Open and close are almost the same
        data['doji_signal'] = np.where(
            abs(data['open'] - data['close']) <= self.doji_threshold * (data['high'] - data['low']), 1, 0
        )
        print(f"Doji signals detected: {data['doji_signal'].sum()}")  # Debugging statement
        return data

    def detect_engulfing(self, data):
        """
        Detect Engulfing candlestick pattern.

        :param data: DataFrame with columns ['timestamp', 'open', 'high', 'low', 'close'].
        :return: DataFrame with 'bullish_engulfing_signal' and 'bearish_engulfing_signal' columns added.
        """
        print("Detecting Engulfing patterns...")  # Debugging statement
        # Bullish Engulfing
        data['bullish_engulfing_signal'] = np.where(
            (data['close'] > data['open']) &
            (data['close'].shift(1) < data['open'].shift(1)) &
            (data['close'] > data['open'].shift(1)) &
            (data['open'] < data['close'].shift(1)), 1, 0
        )

        # Bearish Engulfing
        data['bearish_engulfing_signal'] = np.where(
            (data['close'] < data['open']) &
            (data['close'].shift(1) > data['open'].shift(1)) &
            (data['close'] < data['open'].shift(1)) &
            (data['open'] > data['close'].shift(1)), 1, 0
        )

        print(f"Engulfing signals detected - Bullish: {data['bullish_engulfing_signal'].sum()}, Bearish: {data['bearish_engulfing_signal'].sum()}")  # Debugging statement
        return data