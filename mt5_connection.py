import MetaTrader5 as mt5
import logging
import json
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Path to the configuration file
CONFIG_FILE = "config.json"

# Default configurations
DEFAULT_MT5_ACCOUNT = {
    "login": "",
    "password": "",
    "server": ""
}

DEFAULT_BOT_SETTINGS = {
    "symbol": "EURUSD",
    "timeframe": "H1",
    "risk_per_trade": 1.0,
    "daily_loss_limit": 100.0
}


def load_config():
    """
    Load configurations from the JSON file.

    :return: Dictionary containing MT5 account and bot settings.
    """
    try:
        if not os.path.exists(CONFIG_FILE):
            logging.warning(f"Config file '{CONFIG_FILE}' not found. Using default configurations.")
            return {
                "mt5_account": DEFAULT_MT5_ACCOUNT,
                "bot_settings": DEFAULT_BOT_SETTINGS
            }

        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
            logging.info("Configurations loaded successfully.")
            return config
    except json.JSONDecodeError:
        logging.error(f"Invalid JSON format in '{CONFIG_FILE}'. Using default configurations.")
        return {
            "mt5_account": DEFAULT_MT5_ACCOUNT,
            "bot_settings": DEFAULT_BOT_SETTINGS
        }
    except Exception as e:
        logging.error(f"Error loading configurations: {e}")
        return {
            "mt5_account": DEFAULT_MT5_ACCOUNT,
            "bot_settings": DEFAULT_BOT_SETTINGS
        }


def initialize_mt5(mt5_account):
    """
    Initialize and log in to the MT5 account.

    :param mt5_account: Dictionary containing MT5 account credentials (login, password, server)
    :return: True if initialization and login are successful, False otherwise
    """
    try:
        if not mt5.initialize():
            logging.error("Initialize() failed, error code = %s", mt5.last_error())
            return False

        account_info = mt5.login(
            login=mt5_account["login"],
            password=mt5_account["password"],
            server=mt5_account["server"]
        )

        if account_info:
            logging.info(f"Logged in to account #{mt5_account['login']}")
            return True
        else:
            logging.error("Failed to log in, error code = %s", mt5.last_error())
            return False
    except Exception as e:
        logging.error(f"Error initializing MT5: {e}")
        return False


def shutdown_mt5():
    """
    Shutdown the MT5 connection.
    """
    try:
        mt5.shutdown()
        logging.info("MT5 connection closed.")
    except Exception as e:
        logging.error(f"Error shutting down MT5: {e}")


def reconnect_mt5(mt5_account, max_retries=3):
    """
    Reconnect to the MT5 account.

    :param mt5_account: Dictionary containing MT5 account credentials (login, password, server)
    :param max_retries: Maximum number of reconnection attempts
    :return: True if reconnection is successful, False otherwise
    """
    for _ in range(max_retries):
        if initialize_mt5(mt5_account):
            return True
    return False


def main():
    """
    Main function to test the MT5 connection.
    """
    # Load configurations
    config = load_config()
    if not config:
        logging.error("Failed to load configurations. Exiting.")
        return

    # Extract MT5 account details
    mt5_account = config.get("mt5_account", DEFAULT_MT5_ACCOUNT)

    # Initialize MT5 connection
    if not initialize_mt5(mt5_account):
        logging.error("Failed to initialize MT5. Exiting.")
        return

    # Perform additional operations here (e.g., fetch data, place trades, etc.)

    # Shutdown MT5 connection
    shutdown_mt5()


if __name__ == "__main__":
    main()