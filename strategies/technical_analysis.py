# strategies/technical_analysis.py

import pandas as pd
import talib

class TechnicalAnalysis:
    def __init__(self, df):
        self.df = df

    def calculate_indicators(self):
        """
        Calculate all the technical indicators.
        """
        # Moving Averages
        self.df['MA_50'] = talib.SMA(self.df['close'], timeperiod=50)
        self.df['MA_200'] = talib.SMA(self.df['close'], timeperiod=200)

        # RSI
        self.df['RSI'] = talib.RSI(self.df['close'], timeperiod=14)

        # MACD
        self.df['MACD'], self.df['MACD_signal'], self.df['MACD_hist'] = talib.MACD(
            self.df['close'], fastperiod=12, slowperiod=26, signalperiod=9
        )

        # Bollinger Bands
        self.df['upper_band'], self.df['middle_band'], self.df['lower_band'] = talib.BBANDS(
            self.df['close'], timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
        )

        # Add more indicators as needed...

    def identify_chart_patterns(self):
        """
        Identify chart patterns like triangles, head and shoulders, etc.
        """
        # Head and Shoulders pattern
        self.df['head_shoulders'] = talib.CDLHARAMI(self.df['open'], self.df['high'], self.df['low'], self.df['close'])

        # Hammer pattern
        self.df['hammer'] = talib.CDLHAMMER(self.df['open'], self.df['high'], self.df['low'], self.df['close'])

        # Engulfing pattern
        self.df['engulfing'] = talib.CDLENGULFING(self.df['open'], self.df['high'], self.df['low'], self.df['close'])

        # Doji pattern
        self.df['doji'] = talib.CDLDOJI(self.df['open'], self.df['high'], self.df['low'], self.df['close'])

        # Shooting Star pattern
        self.df['shooting_star'] = talib.CDLSHOOTINGSTAR(self.df['open'], self.df['high'], self.df['low'], self.df['close'])    
    def identify_candlestick_patterns(self):
        """
        Identify candlestick patterns like doji, engulfing, etc.
        """
        # Example: Engulfing pattern detection
        self.df['engulfing'] = talib.CDLENGULFING(self.df['open'], self.df['high'], self.df['low'], self.df['close'])

    def identify_support_resistance(self):
        """
        Identify key support and resistance levels.
        """
        # Example: Using pivot points
        self.df['pivot'] = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        self.df['support1'] = (2 * self.df['pivot']) - self.df['high']
        self.df['resistance1'] = (2 * self.df['pivot']) - self.df['low']

    def analyze(self):
        """
        Perform all technical analysis.
        """
        self.calculate_indicators()
        self.identify_chart_patterns()
        self.identify_candlestick_patterns()
        self.identify_support_resistance()
        return self.df