import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define the LSTM model
class LSTMTradingModel(nn.Module):
    """
    LSTM model using PyTorch.
    """
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(LSTMTradingModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 25),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(25, output_size)
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])  # Use the output of the last time step
        return out

# Preprocess data function
def preprocess_data(data, lookback: int = 60):
    """
    Preprocess data for the LSTM model.

    :param data: DataFrame with OHLC data.
    :param lookback: Number of time steps to look back (default: 60).
    :return: Tuple of (X, y, scaler, target_scaler).
    """
    # Ensure required columns are present
    required_columns = ['timestamp', 'open', 'high', 'low', 'close']
    if not all(col in data.columns for col in required_columns):
        raise ValueError(f"Input data must contain the following columns: {required_columns}")

    # Extract the 'close' column as the target variable
    target = data['close'].values.reshape(-1, 1)

    # Scale the target variable
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaled = target_scaler.fit_transform(target)

    # Create input features (X) and target (y)
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data.iloc[i - lookback:i].drop(columns=['timestamp', 'close']).values)
        y.append(target_scaled[i, 0])

    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)

    # Scale the input features
    scaler = MinMaxScaler(feature_range=(0, 1))
    X = np.array([scaler.fit_transform(x) for x in X])

    return X, y, scaler, target_scaler

# Train the LSTM model
def train_lstm_model(X_train, y_train, X_val, y_val, input_size, epochs=50, batch_size=32, learning_rate=0.001):
    """
    Train the LSTM model using PyTorch.

    :param X_train: Training input data.
    :param y_train: Training target data.
    :param X_val: Validation input data.
    :param y_val: Validation target data.
    :param input_size: Number of input features.
    :param epochs: Number of training epochs (default: 50).
    :param batch_size: Batch size for training (default: 32).
    :param learning_rate: Learning rate for the optimizer (default: 0.001).
    :return: Trained LSTM model.
    """
    # Convert data to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    # Create DataLoader
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Initialize model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMTradingModel(input_size=input_size).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val.to(device))
            val_loss = criterion(val_outputs, y_val.to(device))

        logging.info(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item()}, Val Loss: {val_loss.item()}")

    # Save the model
    torch.save(model.state_dict(), 'best_lstm_model.pth')
    logging.info("Model saved to best_lstm_model.pth")

    return model

# Example usage
if __name__ == "__main__":
    # Generate sample data
    data = {
        'timestamp': pd.date_range(start='2023-01-01', periods=1000, freq='D'),
        'open': np.random.random(1000) * 100,
        'high': np.random.random(1000) * 100 + 10,
        'low': np.random.random(1000) * 100 - 10,
        'close': np.random.random(1000) * 100,
    }
    df = pd.DataFrame(data)

    # Preprocess the data
    try:
        X, y, scaler, target_scaler = preprocess_data(df, lookback=60)
    except ValueError as e:
        print(f"Error during data preprocessing: {e}")
        exit()

    # Split data into training and validation sets
    split = int(0.8 * len(X))  # 80% training, 20% validation
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Train the model
    input_size = X_train.shape[2]  # Number of input features
    model = train_lstm_model(X_train, y_train, X_val, y_val, input_size=input_size, epochs=50, batch_size=32, learning_rate=0.001)