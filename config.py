# config.py

MT5_ACCOUNT = {
    "login": 89537302  ,          # Replace with your MT5 account login
    "password": "W-Gx0fCn", # Replace with your MT5 account password
    "server": "MetaQuotes-Demo"     # Replace with your MT5 server
}

BOT_SETTINGS = {
    "symbols": ["EURUSD", "GBPUSD"],  # List of symbols to trade
    "timeframe": "H1",               # Default timeframe
    "risk_percent": 1,               # Risk 1% of account balance per trade
    "stop_loss_pips": 20,            # Stop-loss of 20 pips
    "take_profit_pips": 40,          # Take-profit of 40 pips
    "log_level": "INFO"              # Logging level
}