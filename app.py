import json
import sys
import os
import time
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import pandas as pd
from testrun_snippet import detector

# Add the project root directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Initialize Flask app
app = Flask(__name__)

# Path to the configuration file
CONFIG_FILE = "config.json"

# Default configurations
DEFAULT_MT5_ACCOUNT = {
    "login": "",
    "password": "",
    "server": ""
}

DEFAULT_BOT_SETTINGS = {
    "symbols": [],
    "timeframe": "H1",
    "risk_percent": 1,
    "stop_loss_pips": 20,
    "take_profit_pips": 40,
    "log_level": "INFO"
}

def load_config():
    """Load configurations from the file."""
    try:
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"mt5_account": DEFAULT_MT5_ACCOUNT, "bot_settings": DEFAULT_BOT_SETTINGS}

def save_config(mt5_account, bot_settings):
    """Save configurations to the file."""
    config = {
        "mt5_account": mt5_account,
        "bot_settings": bot_settings
    }
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=4)

class TradingBot:
    """
    Main trading bot that integrates chart pattern detection, risk management, and trade execution.
    """
    def __init__(self, mt5_account, bot_settings):
        """
        Initialize the trading bot.

        :param mt5_account: Dictionary containing MT5 account details.
        :param bot_settings: Dictionary containing bot settings.
        """
        self.mt5_account = mt5_account
        self.bot_settings = bot_settings
        self.symbols = bot_settings["symbols"]
        self.timeframe = bot_settings["timeframe"]
        self.risk_percent = bot_settings["risk_percent"]
        self.stop_loss_pips = bot_settings["stop_loss_pips"]
        self.take_profit_pips = bot_settings["take_profit_pips"]
        self.log_level = bot_settings["log_level"]

    def fetch_live_data(self, symbol):
        """
        Fetch live market data (simulated for this example).

        :param symbol: Trading symbol (e.g., EURUSD).
        :return: DataFrame with live market data.
        """
        # Simulated data for demonstration
        data = {
            'timestamp': [datetime.now()],
            'open': [np.random.uniform(100, 105)],
            'high': [np.random.uniform(105, 110)],
            'low': [np.random.uniform(95, 100)],
            'close': [np.random.uniform(100, 105)]
        }
        return pd.DataFrame(data)

    def execute_trade(self, symbol, signal, entry_price, stop_loss, take_profit):
        """
        Execute a trade based on the signal.

        :param symbol: Trading symbol (e.g., EURUSD).
        :param signal: Trade signal ('buy' or 'sell').
        :param entry_price: Entry price of the trade.
        :param stop_loss: Stop-loss price.
        :param take_profit: Take-profit price.
        """
        risk_amount = self.risk_percent / 100  # Convert percentage to decimal
        risk_per_unit = abs(entry_price - stop_loss)
        position_size = risk_amount / risk_per_unit

        if signal == 'buy':
            print(f"Executing BUY order for {symbol}: Entry={entry_price}, SL={stop_loss}, TP={take_profit}, Size={position_size:.2f}")
        elif signal == 'sell':
            print(f"Executing SELL order for {symbol}: Entry={entry_price}, SL={stop_loss}, TP={take_profit}, Size={position_size:.2f}")

    def run(self):
        """
        Main loop to run the trading bot.
        """
        for symbol in self.symbols:
            print(f"Running bot for symbol: {symbol}")
            while True:
                # Fetch live data
                live_data = self.fetch_live_data(symbol)
                print("Fetched live data:")  # Debugging statement
                print(live_data)  # Debugging statement

                # Detect patterns
                live_data = detector.detect_triangles(live_data)
                live_data = detector.detect_head_and_shoulders(live_data)
                live_data = detector.detect_doji(live_data)
                live_data = detector.detect_engulfing(live_data)

                # Execute trades based on detected patterns
                for index, row in live_data.iterrows():
                    if row['ascending_triangle'] == 1:
                        entry_price = row['close']
                        stop_loss = entry_price * (1 - self.stop_loss_pips / 10000)  # Convert pips to price
                        take_profit = entry_price * (1 + self.take_profit_pips / 10000)  # Convert pips to price
                        self.execute_trade(symbol, 'buy', entry_price, stop_loss, take_profit)

                    if row['head_and_shoulders'] == 1:
                        entry_price = row['close']
                        stop_loss = entry_price * (1 + self.stop_loss_pips / 10000)  # Convert pips to price
                        take_profit = entry_price * (1 - self.take_profit_pips / 10000)  # Convert pips to price
                        self.execute_trade(symbol, 'sell', entry_price, stop_loss, take_profit)

                # Wait before the next iteration (e.g., 1 minute)
                time.sleep(60)

@app.route("/", methods=["GET", "POST"])
def index():
    config = load_config()

    if request.method == "POST":
        # Update MT5 account details
        mt5_account = {
            "login": int(request.form["mt5_login"]),
            "password": request.form["mt5_password"],
            "server": request.form["mt5_server"]
        }

        # Update bot settings
        bot_settings = {
            "symbols": request.form["symbols"].split(","),
            "timeframe": request.form["timeframe"],
            "risk_percent": float(request.form["risk_percent"]),
            "stop_loss_pips": int(request.form["stop_loss_pips"]),
            "take_profit_pips": int(request.form["take_profit_pips"]),
            "log_level": request.form["log_level"]
        }

        # Save configurations to the file
        save_config(mt5_account, bot_settings)
        return redirect(url_for("success"))

    return render_template("index.html", mt5_account=config["mt5_account"], bot_settings=config["bot_settings"])

@app.route("/success")
def success():
    config = load_config()
    return render_template("success.html", mt5_account=config["mt5_account"], bot_settings=config["bot_settings"])

if __name__ == "__main__":
    # Load configurations
    config = load_config()
    mt5_account = config["mt5_account"]
    bot_settings = config["bot_settings"]

    # Initialize and run the trading bot in a separate thread
    bot = TradingBot(mt5_account, bot_settings)
    import threading
    bot_thread = threading.Thread(target=bot.run)
    bot_thread.daemon = True  # Daemonize thread to stop it when the main program exits
    bot_thread.start()

    # Run the Flask app
    app.run(debug=True)