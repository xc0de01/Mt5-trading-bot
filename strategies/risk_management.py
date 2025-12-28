import logging
import numpy as np

class RiskManagement:
    def __init__(self, account_balance, risk_per_trade=0.01, max_drawdown=0.10):
        """
        Initialize the Risk Manager.

        :param account_balance: Current account balance.
        :param risk_per_trade: Risk percentage per trade (e.g., 0.01 for 1%).
        :param max_drawdown: Maximum allowable drawdown as a percentage (e.g., 0.10 for 10%).
        """
        self.account_balance = account_balance
        self.risk_per_trade = risk_per_trade
        self.max_drawdown = max_drawdown
        self.initial_balance = account_balance
        self.current_drawdown = 0.0

    def calculate_position_size(self, entry_price, stop_loss_price):
        """
        Calculate the position size based on the risk per trade.

        :param entry_price: Entry price of the trade.
        :param stop_loss_price: Stop-loss price.
        :return: Position size in units.
        """
        risk_amount = self.account_balance * self.risk_per_trade
        risk_per_share = abs(entry_price - stop_loss_price)
        if risk_per_share == 0:
            logging.warning("Stop-loss price is equal to entry price. Position size set to 0.")
            return 0
        position_size = risk_amount / risk_per_share
        return position_size

    def set_stop_loss_take_profit(self, entry_price, atr, risk_reward_ratio=2):
        """
        Set stop-loss and take-profit levels based on ATR and risk-reward ratio.

        :param entry_price: Entry price of the trade.
        :param atr: Average True Range (ATR) value.
        :param risk_reward_ratio: Desired risk-reward ratio (e.g., 2 for 1:2).
        :return: Tuple of (stop_loss, take_profit).
        """
        stop_loss = entry_price - (atr * 1.5)  # Example: 1.5 times ATR
        take_profit = entry_price + (atr * 1.5 * risk_reward_ratio)
        return stop_loss, take_profit

    def adjust_risk_based_on_volatility(self, atr, max_risk=0.02):
        """
        Adjust risk per trade based on market volatility (ATR).

        :param atr: Average True Range (ATR) value.
        :param max_risk: Maximum risk per trade (e.g., 0.02 for 2%).
        """
        if atr > 0.01:  # High volatility
            self.risk_per_trade = max_risk * 0.5  # Reduce risk
        else:  # Low volatility
            self.risk_per_trade = max_risk  # Use maximum risk

    def adjust_stop_loss_based_on_order_blocks(self, data, entry_price):
        """
        Adjust stop-loss dynamically based on Order Blocks.

        :param data: DataFrame with detected Order Blocks.
        :param entry_price: Entry price of the trade.
        :return: Adjusted stop-loss price.
        """
        if 'order_block_signal' in data.columns and data['order_block_signal'].iloc[-1]:
            stop_loss = data['low'].iloc[-1] if entry_price > data['close'].iloc[-1] else data['high'].iloc[-1]
            return stop_loss
        return None

    def adjust_stop_loss_based_on_support_resistance(self, data, entry_price):
        """
        Adjust stop-loss dynamically based on Support/Resistance.

        :param data: DataFrame with detected Support/Resistance levels.
        :param entry_price: Entry price of the trade.
        :return: Adjusted stop-loss price.
        """
        if 'support_resistance_signal' in data.columns and data['support_resistance_signal'].iloc[-1]:
            stop_loss = data['support_level'].iloc[-1] if entry_price > data['close'].iloc[-1] else data['resistance_level'].iloc[-1]
            return stop_loss
        return None

    def adjust_stop_loss_based_on_ict_ote(self, data, entry_price):
        """
        Adjust stop-loss dynamically based on ICT Optimal Trade Entry (OTE).

        :param data: DataFrame with detected ICT OTE zones.
        :param entry_price: Entry price of the trade.
        :return: Adjusted stop-loss price.
        """
        if 'ict_ote_signal' in data.columns and data['ict_ote_signal'].iloc[-1]:
            stop_loss = data['ote_zone'].iloc[-1] * 0.99  # 1% below OTE zone
            return stop_loss
        return None

    def check_drawdown(self):
        """
        Check if the current drawdown exceeds the maximum allowable drawdown.

        :return: True if drawdown is within limits, False otherwise.
        """
        self.current_drawdown = (self.initial_balance - self.account_balance) / self.initial_balance
        return self.current_drawdown <= self.max_drawdown

    def update_account_balance(self, profit):
        """
        Update the account balance after a trade.

        :param profit: Profit or loss from the trade.
        """
        self.account_balance += profit

    def risk_of_ruin(self, win_rate, avg_win, avg_loss):
        """
        Calculate the risk of ruin based on win rate, average win, and average loss.

        :param win_rate: Win rate as a percentage (e.g., 0.60 for 60%).
        :param avg_win: Average profit per winning trade.
        :param avg_loss: Average loss per losing trade.
        :return: Risk of ruin as a percentage.
        """
        if avg_loss == 0:
            return 0.0

        risk_per_trade = self.risk_per_trade
        k = avg_win / abs(avg_loss)
        risk_of_ruin = ((1 - win_rate) / win_rate) ** (self.account_balance / abs(avg_loss))
        return risk_of_ruin