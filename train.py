import os
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
from sklearn.model_selection import train_test_split
from model.xgboost_model import XGBoostTradingModel, load_best_model, save_model
from utils.metrics import sharpe_ratio

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = -np.inf

    def __call__(self, score):
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

def prepare_xgboost_features(df: pd.DataFrame) -> tuple:
    """
    Prepare features specifically for XGBoost - no sequence dependency needed.
    """
    # Feature columns (must match preprocess.py)
    feature_cols = [
        'open', 'high', 'low', 'close', 'volume',
        'rsi', 'macd', 'macd_signal', 'macd_histogram',
        'bb_upper', 'bb_middle', 'bb_lower', 'bb_percent',
        'ema_short', 'ema_long',
        'hour_sin', 'hour_cos', 'dayofweek_sin', 'dayofweek_cos'
    ]
    
    # Remove rows with NaN
    df_clean = df.dropna()
    
    # Get features and target
    X = df_clean[feature_cols].values.astype(np.float32)
    y = df_clean['scaled_target'].values.astype(np.float32)
    
    return X, y, feature_cols

def train_model():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    train_config = config['training']
    logging_config = config['logging']
    
    # Load processed data
    processed_path = config['data']['path_processed']
    df = pd.read_parquet(processed_path)
    
    print(f"Loaded data with shape: {df.shape}")
    
    # Time-based split (same logic as before)
    train_ratio = 1 - train_config['val_split_ratio'] - train_config['test_split_ratio']
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + train_config['val_split_ratio']))
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    print(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Prepare data for XGBoost
    X_train, y_train, feature_cols = prepare_xgboost_features(train_df)
    X_val, y_val, _ = prepare_xgboost_features(val_df)
    
    print(f"Training data shape: {X_train.shape}, Validation data shape: {X_val.shape}")
    
    # Create new model
    model = XGBoostTradingModel()
    
    # Train the model
    val_mse = model.train(X_train, y_train, X_val, y_val)
    
    # Make predictions for validation set
    val_preds = model.predict(X_val)
    
    # Convert predictions to actual returns for Sharpe calculation
    target_scaler = joblib.load(processed_path.replace('.parquet', '_target_scaler.pkl'))
    val_returns_scaled = val_preds
    val_returns = target_scaler.inverse_transform(val_returns_scaled.reshape(-1, 1)).ravel()
    
    # Create trading strategy and calculate Sharpe ratio
    val_df_clean = val_df.dropna()
    if len(val_df_clean) >= len(val_returns):
        val_df_copy = val_df_clean.iloc[:len(val_returns)].copy()
        val_df_copy['predicted_return'] = val_returns
        val_df_copy['signal'] = (val_df_copy['predicted_return'] > 0).astype(int)
        val_df_copy['strategy_return'] = val_df_copy['signal'] * val_df_copy['target']
        
        # Calculate validation Sharpe ratio on strategy returns
        val_returns_series = val_df_copy['strategy_return']
        val_sharpe = sharpe_ratio(val_returns_series)
    else:
        # Fallback if data lengths don't match
        val_sharpe = -val_mse  # Use negative MSE as proxy
    
    print(f"Validation Sharpe Ratio: {val_sharpe:.3f}")
    
    # Always save the model after training
    save_model(model, val_sharpe)
    print(f"Model saved with Sharpe: {val_sharpe:.3f}")
    
    # Print feature importance
    print("\nTop 10 Most Important Features:")
    importance_df = model.get_feature_importance(feature_cols)
    print(importance_df.head(10))
    
    # Save feature importance
    importance_df.to_csv("model/feature_importance.csv", index=False)
    
    print(f"Training completed. Best Sharpe ratio: {val_sharpe:.3f}")
    
    return model, val_sharpe

def evaluate_test_set():
    """
    Evaluate the trained model on the test set.
    """
    # Check if model exists
    model_path = "model/xgboost_model.joblib"
    if not os.path.exists(model_path):
        print("Warning: No trained model found for testing. Please run train_model() first.")
        return
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    train_config = config['training']
    
    # Load processed data
    processed_path = config['data']['path_processed']
    df = pd.read_parquet(processed_path)
    
    # Time-based split to get test set
    train_ratio = 1 - train_config['val_split_ratio'] - train_config['test_split_ratio']
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + train_config['val_split_ratio']))
    
    test_df = df.iloc[val_end:]
    
    # Load trained model
    model = XGBoostTradingModel()
    model.load_model(model_path)
    
    # Prepare test data
    X_test, y_test, feature_cols = prepare_xgboost_features(test_df)
    
    print(f"Test data shape: {X_test.shape}")
    
    # Make predictions
    test_preds = model.predict(X_test)
    
    # Convert predictions to actual returns
    target_scaler = joblib.load(processed_path.replace('.parquet', '_target_scaler.pkl'))
    test_returns_scaled = test_preds
    test_returns = target_scaler.inverse_transform(test_returns_scaled.reshape(-1, 1)).ravel()
    
    # Create trading strategy and calculate metrics
    test_df_clean = test_df.dropna()
    if len(test_df_clean) >= len(test_returns):
        test_df_copy = test_df_clean.iloc[:len(test_returns)].copy()
        test_df_copy['predicted_return'] = test_returns
        test_df_copy['signal'] = (test_df_copy['predicted_return'] > 0).astype(int)
        test_df_copy['strategy_return'] = test_df_copy['signal'] * test_df_copy['target']
        
        # Calculate test metrics
        test_returns_series = test_df_copy['strategy_return']
        test_sharpe = sharpe_ratio(test_returns_series)
        
        print(f"\nTest Set Results:")
        print(f"Sharpe Ratio: {test_sharpe:.3f}")
        print(f"Total Return: {test_returns_series.sum():.4f}")
        print(f"Volatility: {test_returns_series.std():.4f}")
        print(f"Max Drawdown: {test_returns_series.expanding().apply(lambda x: (x.cumprod() / x.cumprod().expanding().max() - 1).min()).min():.4f}")
        
        # Save test results
        test_df_copy[['predicted_return', 'signal', 'strategy_return']].to_csv("model/test_results.csv")
        print("Test results saved to model/test_results.csv")
    else:
        print("Warning: Test data length mismatch")

if __name__ == "__main__":
    model, best_sharpe = train_model()
    evaluate_test_set()