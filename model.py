"""MLP 预测模型"""
import copy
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

    def __init__(self, input_dim: int, hidden_layers: List[int] = None, dropout: float = None):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = config.MLP_HIDDEN_LAYERS
        if dropout is None:
            dropout = config.MLP_DROPOUT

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


def prepare_training_data(
    data: Dict[str, pd.DataFrame],
    feature_cols: List[str],
    target_col: str = 'return_next',
    min_samples: int = 100,
) -> Tuple[np.ndarray, np.ndarray, List[str], pd.DatetimeIndex]:
    """准备训练数据：返回原始（未标准化）特征矩阵 X、目标 y、每行的 symbol 与时间戳

    标准化交给 fit_scaler / apply_scaler，由调用方只在训练段上拟合，避免验证/测试期统计量泄露。
    """
    X_list, y_list, symbols_list, ts_list = [], [], [], []

    for symbol, df in data.items():
        df_clean = df[feature_cols + [target_col]].dropna()
        if len(df_clean) < min_samples:
            continue

        X_list.append(df_clean[feature_cols].values.astype(np.float64))
        y_list.append(df_clean[target_col].values.astype(np.float64))
        symbols_list.extend([symbol] * len(df_clean))
        ts_list.append(df_clean.index)

    if not X_list:
        return np.empty((0, len(feature_cols))), np.empty(0), [], pd.DatetimeIndex([])

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    timestamps = pd.DatetimeIndex(np.concatenate([idx.values for idx in ts_list]))
    return X, y, symbols_list, timestamps


def fit_scaler(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """在给定样本上拟合标准化参数"""
    return X.mean(axis=0), X.std(axis=0) + 1e-8


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def time_split_mask(timestamps: pd.DatetimeIndex, train_fraction: float) -> np.ndarray:
    """按时间（而不是行顺序）切分：返回训练段的布尔掩码"""
    unique_ts = np.sort(timestamps.unique().values)
    cutoff = unique_ts[min(int(len(unique_ts) * train_fraction), len(unique_ts) - 1)]
    return timestamps.values < cutoff


def train_model(X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray,
                epochs: int = None, batch_size: int = None,
                verbose: bool = True) -> MLPRegressor:
    """训练 MLP 模型（输入应已标准化）"""
    if epochs is None:
        epochs = config.MLP_EPOCHS
    if batch_size is None:
        batch_size = config.MLP_BATCH_SIZE
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("训练集或验证集为空")

    input_dim = X_train.shape[1]
    model = MLPRegressor(input_dim)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)

    # BatchNorm 在只剩 1 个样本的尾批上会报错，此时丢弃尾批
    drop_last = len(train_dataset) % batch_size == 1
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float('inf')
    best_model_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    early_stop_patience = 20

    for epoch in range(epochs):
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

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()

        train_loss /= max(len(train_loader), 1)
        val_loss /= max(len(val_loader), 1)

        scheduler.step(val_loss)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Early stopping：深拷贝快照，否则后续训练会原地修改这些张量
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_model_state)
    return model


def predict(model: MLPRegressor, X: np.ndarray) -> np.ndarray:
    """使用模型预测（输入应与训练时同一套标准化）"""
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

    feature_cols = ['momentum_6', 'momentum_12', 'momentum_24', 'volatility',
                    'volume_ma_ratio', 'rsi', 'funding_rate_ma',
                    'momentum_6_rank', 'momentum_12_rank', 'momentum_24_rank',
                    'volatility_rank', 'volume_ma_ratio_rank', 'rsi_rank', 'funding_rate_ma_rank']

    print("\n准备训练数据...")
    X, y, symbols, timestamps = prepare_training_data(data, feature_cols)
    print(f"样本数: {len(X)}, 特征数: {X.shape[1]}")

    # 按时间划分训练集和验证集，并只用训练段拟合标准化
    train_mask = time_split_mask(timestamps, config.TRAIN_TEST_SPLIT)
    mean, std = fit_scaler(X[train_mask])
    Xs = apply_scaler(X, mean, std)
    X_train, X_val = Xs[train_mask], Xs[~train_mask]
    y_train, y_val = y[train_mask], y[~train_mask]

    print(f"\n训练集: {len(X_train)}, 验证集: {len(X_val)}")

    print("\n训练模型...")
    model = train_model(X_train, y_train, X_val, y_val, epochs=50)

    config.MODEL_DIR.mkdir(exist_ok=True)
    torch.save({'model_state': model.state_dict(), 'X_mean': mean, 'X_std': std,
                'feature_cols': feature_cols}, config.MODEL_DIR / "mlp_model.pth")
    print("\n模型已保存")
