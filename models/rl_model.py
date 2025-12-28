# models/rl_model.py
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from typing import Tuple, Optional
import logging
from scipy.signal import savgol_filter
import torch

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
class EnhancedTradingEnv(gym.Env):
    """Advanced Trading Environment with SMC, Support/Resistance, and Multi-modal Inputs"""
    
    def __init__(self, df: pd.DataFrame, lstm_predictions: np.ndarray, initial_balance_range: Tuple[float, float] = (100, 200)):  # Modified to accept range
        super(EnhancedTradingEnv, self).__init__()
        
        # Validate input data
        if df.isnull().values.any():
            raise ValueError("DataFrame contains NaN values. Clean data before initializing environment.")
            
        # Market data and predictions
        self.df = df
        self.lstm_predictions = self._smooth_predictions(lstm_predictions)
        self.current_step = 0

        # Trading parameters
        self.initial_balance_range = initial_balance_range  # Store balance range
        self.initial_balance = None  # Will be set during reset
        self.balance = None  # Will be set during reset
        self.position = 0  # 0: flat, 1: long, -1: short
        self.entry_price = 0
        self.position_holding_time = 0
        self.max_steps = len(df) - 1

        # Risk management parameters
        self.atr = self.df['atr'].values
        self.volatility_factor = 1.0
        self.stop_loss = 0

        # Enhanced action space (continuous)
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        
        # State space with 25 features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(23,),
            dtype=np.float32
        )

    def _smooth_predictions(self, predictions: np.ndarray, window: int = 5) -> np.ndarray:
        """Apply smoothing to LSTM predictions"""
        return savgol_filter(predictions, window, 2)

    def _get_state(self) -> np.ndarray:
        """Feature engineering with robust normalization"""
        row = self.df.iloc[self.current_step]
        
        # Safe normalization functions
        def safe_norm(x, mean, std):
            return (x - mean) / (std + 1e-8)
            
        def safe_divide(a, b):
            return np.divide(a, b, out=np.zeros_like(a), where=b != 0)

        # Calculate normalized features
        price_features = [
            safe_norm(row['close'], self.df['close'].mean(), self.df['close'].std()),
            safe_divide(row['high'] - row['low'], row['close'])
        ]

        indicator_features = [
            row['rsi'] / 100,
            row['macd'] / 100,
            safe_divide(row['atr'], row['close']),
            safe_divide(row['vwap'] - row['close'], row['close']),
            row['adx'] / 100,
            row['obv'] / 1e6,
            row['cci'] / 100,
            row['supertrend']
        ]

        smc_features = [
            row['liquidity_zone'],
            row['institutional_footprint'],
            row['order_block'],
            row['imbalance']
        ]

        support_resistance = [
            safe_divide(row['pivot'], row['close']),
            safe_divide(row['s1'], row['close']),
            safe_divide(row['r1'], row['close'])
        ]

        market_context = [
            self.lstm_predictions[self.current_step],
            (self.balance - self.initial_balance) / self.initial_balance,  # Normalized by balance
            self.position,
            self.position_holding_time / 100,
            self.volatility_factor,
            self.stop_loss / row['close'] if self.stop_loss else 0
        ]

        return np.concatenate([
            price_features,
            indicator_features,
            smc_features,
            support_resistance,
            market_context
        ], dtype=np.float32)

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, dict]:
        """Reset environment with random initial balance"""
        super().reset(seed=seed)
        
        # Randomize initial balance within the specified range
        self.initial_balance = np.random.uniform(
            low=self.initial_balance_range[0],
            high=self.initial_balance_range[1]
        )
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.position_holding_time = 0
        self.current_step = 0
        self.volatility_factor = np.clip(
            self.atr[0] / self.df['close'].iloc[0], 
            0.5, 2.0
        )
        return self._get_state(), {}


    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one trading step with slippage and commission"""
        if self.current_step >= self.max_steps:
            raise StopIteration("End of data reached")

        current_price = self.df.iloc[self.current_step]['close']
        reward = 0
        done = False
        truncated = False
        info = {}

        # Action interpretation with position sizing constraints
        position_size = np.clip(action[0], -1, 1)
        stop_loss_adjustment = np.clip(action[1], -0.5, 0.5)

        # Execute position change with 0.1% commission
        if position_size > 0.2 and self.position <= 0:
            self._enter_long(position_size, current_price)
            self.balance *= 0.999  # Commission
        elif position_size < -0.2 and self.position >= 0:
            self._enter_short(position_size, current_price)
            self.balance *= 0.999  # Commission
        elif abs(position_size) < 0.1:
            self._close_position(current_price)
            self.balance *= 0.999  # Commission

        # Update dynamic parameters
        self._update_volatility(current_price)
        self._adjust_stop_loss(stop_loss_adjustment, current_price)

        # Calculate reward with penalty for excessive trading
        reward = self._calculate_risk_adjusted_reward(current_price) - abs(action[0]) * 0.01

        # Move to next step
        self.current_step += 1
        self.position_holding_time += 1
        done = self.current_step >= self.max_steps

        return self._get_state(), reward, done, truncated, info

    def _enter_long(self, size: float, current_price: float):
        """Position entry with slippage simulation"""
        slippage = np.random.uniform(0.9995, 1.0005)
        entry_price = current_price * slippage
        
        max_position = self.balance * 0.1 * self.volatility_factor
        self.position = min(size, max_position)
        self.entry_price = entry_price
        self.position_holding_time = 0

    def _enter_short(self, size: float, current_price: float):
        """Short entry with slippage simulation"""
        slippage = np.random.uniform(0.9995, 1.0005)
        entry_price = current_price * slippage
        
        max_position = self.balance * 0.1 * self.volatility_factor
        self.position = max(size, -max_position)
        self.entry_price = entry_price
        self.position_holding_time = 0

    def _close_position(self, current_price: float):
        """Position closing with market impact"""
        if self.position == 0:
            return

        slippage = np.random.uniform(0.9995, 1.0005)
        exit_price = current_price * slippage
        
        if self.position > 0:
            profit = (exit_price - self.entry_price) / self.entry_price
        else:
            profit = (self.entry_price - exit_price) / self.entry_price

        self.balance *= (1 + profit * abs(self.position))
        self.position = 0
        self.entry_price = 0
        self.position_holding_time = 0

    def _calculate_risk_adjusted_reward(self, current_price: float) -> float:
        """Multi-factor reward calculation with drawdown protection"""
        if self.position == 0 or current_price <= 0:
            return 0.0

        # Calculate raw PnL
        if self.position > 0:
            pnl = (current_price - self.entry_price) / self.entry_price
        else:
            pnl = (self.entry_price - current_price) / self.entry_price

        # Risk components
        volatility = self.atr[self.current_step] / current_price
        time_decay = -0.0001 * self.position_holding_time ** 1.5
        drawdown_penalty = -0.01 * (self.initial_balance - self.balance) / self.initial_balance
        
        # Position quality assessment
        prediction_error = abs(self.lstm_predictions[self.current_step] - current_price) / current_price
        prediction_penalty = -0.1 * prediction_error
        
        # Combine components
        return (pnl * 10 - volatility * 2 + time_decay + drawdown_penalty + prediction_penalty) * 100

    def _update_volatility(self, current_price: float):
        """Dynamic volatility scaling with smoothing"""
        if self.current_step < len(self.atr):
            new_volatility = self.atr[self.current_step] / current_price
            self.volatility_factor = np.clip(
                0.9 * self.volatility_factor + 0.1 * new_volatility,
                0.5, 2.0
            )

    def _adjust_stop_loss(self, adjustment: float, current_price: float):
        """Adaptive stop loss management"""
        base_sl = self.atr[self.current_step] * 1.5 if self.current_step < len(self.atr) else current_price * 0.05
        self.stop_loss = current_price * (1 - base_sl * (1 + adjustment))

class TensorboardCallback(BaseCallback):
    """Enhanced monitoring with portfolio metrics"""
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)
        self.episode_returns = []
        
    def _on_step(self) -> bool:
        if "env" in self.locals:
            env = self.locals['env']
            if isinstance(env, DummyVecEnv):
                # Access the underlying environment
                env = env.envs[0]
            
            # Log key metrics
            if hasattr(env, 'balance'):
                self.logger.record('balance', env.balance)
                # Add normalized return
                if hasattr(env, 'initial_balance'):
                    normalized_return = (env.balance / env.initial_balance - 1) * 100
                    self.logger.record('normalized_return', normalized_return)
            if hasattr(env, 'position'):
                self.logger.record('position', env.position)
            if hasattr(env, 'volatility_factor'):
                self.logger.record('volatility', env.volatility_factor)
            if hasattr(env, 'position_holding_time'):
                self.logger.record('holding_time', env.position_holding_time)
            
            # Calculate Sharpe ratio
            if len(self.episode_returns) > 1:
                returns = np.array(self.episode_returns)
                sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
                self.logger.record('sharpe', sharpe)
                
        return True
    
    def _on_rollout_end(self) -> None:
        # Calculate episode return
        if "env" in self.locals:
            env = self.locals['env']
            if isinstance(env, DummyVecEnv):
                env = env.envs[0]  # Access the underlying environment
            
            if hasattr(env, 'balance') and hasattr(env, 'initial_balance'):
                episode_return = (env.balance / env.initial_balance - 1) * 100
                self.episode_returns.append(episode_return)
                self.logger.record('episode_return', episode_return)
from stable_baselines3.common.callbacks import EvalCallback
import os

def train_rl_model(df: pd.DataFrame, lstm_predictions: np.ndarray, total_timesteps: int = 1e6) -> PPO:
    """Optimized training process with evaluation callback and model saving"""
    # Environment setup with dynamic balance range
    env = DummyVecEnv([
        lambda: Monitor(EnhancedTradingEnv(
            df, 
            lstm_predictions,
            initial_balance_range=(100, 200)  # Training balance range
        ))
    ])
    env = VecFrameStack(env, n_stack=4)

    # Create a separate evaluation environment with fixed balance
    eval_env = DummyVecEnv([
        lambda: Monitor(EnhancedTradingEnv(
            df,
            lstm_predictions,
            initial_balance_range=(150, 150)  # Fixed evaluation balance
        ))
    ])
    eval_env = VecFrameStack(eval_env, n_stack=4)

    # Set up evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./rl_best_models/",
        log_path="./rl_eval_logs/",
        eval_freq=10000,  # Evaluate every 10,000 steps
        n_eval_episodes=5,  # Number of episodes to evaluate
        deterministic=True,
        render=False,
        verbose=1
    )

    # Hyperparameters optimized for financial data
    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        tensorboard_log="./rl_tensorboard/",
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        max_grad_norm=0.7,
        policy_kwargs={
            'net_arch': {
                'pi': [256, 128],
                'vf': [256, 128]
            },
            'activation_fn': torch.nn.ReLU,
            'ortho_init': True
        }
    )

    # Train the model with evaluation callback
    model.learn(
        total_timesteps=int(total_timesteps),
        callback=[eval_callback, TensorboardCallback()],
        tb_log_name="ppo_trading"
    )

    # Save the final trained model
    model_save_path = "./rl_final_models/ppo_trading_final"
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    model.save(model_save_path)
    logging.info(f"Final model saved to {model_save_path}")

    # Save the best model (already saved by EvalCallback)
    best_model_path = "./rl_best_models/best_model"
    logging.info(f"Best model saved to {best_model_path}")

    logging.info("RL model training completed")
    return model

def test_rl_model(model: PPO, df: pd.DataFrame, lstm_predictions: np.ndarray, silent: bool = False) -> float:
    """Comprehensive backtesting with advanced metrics"""
    env = EnhancedTradingEnv(df, lstm_predictions)
    obs, _ = env.reset()
    
    portfolio_values = []
    returns = []
    trades = []
    
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, truncated, _ = env.step(action)
        
        portfolio_values.append(env.balance)
        returns.append((portfolio_values[-1] / portfolio_values[-2] - 1) if len(portfolio_values) > 1 else 0)
        trades.append(env.position)
        
        if done or truncated:
            # Calculate performance metrics
            sharpe = (np.mean(returns) * 252) / (np.std(returns) * np.sqrt(252) + 1e-8)
            max_drawdown = (np.maximum.accumulate(portfolio_values) - portfolio_values).max()
            sortino = (np.mean(returns) * 252) / (np.std([r for r in returns if r < 0]) * np.sqrt(252) + 1e-8)
            
            if not silent:
                logging.info("\n=== Backtest Results ===")
                logging.info(f"Final Balance: ${env.balance:,.2f}")
                logging.info(f"Total Return: {(env.balance/env.initial_balance-1)*100:.2f}%")
                logging.info(f"Annualized Sharpe: {sharpe:.2f}")
                logging.info(f"Sortino Ratio: {sortino:.2f}")
                logging.info(f"Max Drawdown: {max_drawdown/env.initial_balance*100:.2f}%")
                logging.info(f"Win Rate: {(np.array(returns) > 0).mean()*100:.2f}%")
                logging.info(f"Avg Trade Duration: {np.mean(trades):.1f} steps")
            
            return sharpe  # Return Sharpe ratio for validation