"""MLP 预测模型"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from pathlib import Path
import config


class MLPRegressor(nn.Module):
    """多层感知机回归模型"""

    def __init__(self, input_dim: int, hidden_layers: List[int] = None, dropout: float = 0.3):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = config.MLP_HIDDEN_LAYERS

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class TimeSeriesDataset(Dataset):
    """时间序列数据集"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def prepare_training_data(data: Dict[str, pd.DataFrame], feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """准备训练数据"""
    X_list, y_list, symbols_list = [], [], []

    for symbol, df in data.items():
        # 删除含 NaN 的行
        df_clean = df[feature_cols + ['return_next']].dropna()

        if len(df_clean) < 100:  # 至少需要 100 个样本
            continue

        X = df_clean[feature_cols].values
        y = df_clean['return_next'].values

        X_list.append(X)
        y_list.append(y)
        symbols_list.extend([symbol] * len(X))

    if not X_list:
        return np.array([]), np.array([]), []

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # 标准化特征
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0) + 1e-8
    X = (X - X_mean) / X_std

    return X, y, symbols_list


def train_model(X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray,
                epochs: int = None, batch_size: int = None) -> MLPRegressor:
    """训练 MLP 模型"""
    if epochs is None:
        epochs = config.MLP_EPOCHS
    if batch_size is None:
        batch_size = config.MLP_BATCH_SIZE

    input_dim = X_train.shape[1]
    model = MLPRegressor(input_dim)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float('inf')
    patience_counter = 0
    early_stop_patience = 20

    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_model_state)
    return model


def predict(model: MLPRegressor, X: np.ndarray) -> np.ndarray:
    """使用模型预测"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    X_tensor = torch.FloatTensor(X).to(device)

    with torch.no_grad():
        predictions = model(X_tensor).cpu().numpy().flatten()

    return predictions


if __name__ == "__main__":
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix

    print("加载数据...")
    data = load_all_data()
    data = align_dataframes(data)
    data = calculate_returns(data)
    data = build_feature_matrix(data)

    # 特征列
    feature_cols = ['momentum_6', 'momentum_12', 'momentum_24', 'volatility',
                    'volume_ma_ratio', 'rsi', 'funding_rate_ma',
                    'momentum_6_rank', 'momentum_12_rank', 'momentum_24_rank',
                    'volatility_rank', 'volume_ma_ratio_rank', 'rsi_rank', 'funding_rate_ma_rank']

    print("\n准备训练数据...")
    X, y, symbols = prepare_training_data(data, feature_cols)
    print(f"样本数: {len(X)}, 特征数: {X.shape[1]}")

    # 划分训练集和验证集
    split_idx = int(len(X) * config.TRAIN_TEST_SPLIT)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")

    print("\n训练模型...")
    model = train_model(X_train, y_train, X_val, y_val, epochs=50)

    # 保存模型
    config.MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), config.MODEL_DIR / "mlp_model.pth")
    print("\n模型已保存")
