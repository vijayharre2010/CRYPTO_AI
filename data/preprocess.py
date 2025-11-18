import pandas as pd
import yaml
import os
import numpy as np
import joblib
import sys
from sklearn.preprocessing import StandardScaler

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def preprocess_data():
    """
    Load raw data, add indicators and time features, normalize, save processed data and scalers.
    """
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    data_config = config['data']

    raw_path = data_config['path_raw']
    processed_path = data_config['path_processed']

    df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)

    # Add technical indicators (imported from utils)
    from utils.indicators import add_technical_indicators
    df = add_technical_indicators(df)

    # Add cyclical time features to avoid discontinuity
    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24.0)
    df['dayofweek_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7.0)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7.0)

    # Target: next candle return (regression)
    df['target'] = df['close'].pct_change().shift(-1)

    # Define feature columns (must match model input)
    feature_cols = [
        'open', 'high', 'low', 'close', 'volume',
        'rsi', 'macd', 'macd_signal', 'macd_histogram',
        'bb_upper', 'bb_middle', 'bb_lower', 'bb_percent',
        'ema_short', 'ema_long',
        'hour_sin', 'hour_cos', 'dayofweek_sin', 'dayofweek_cos'
    ]

    # Remove rows with NaN
    df.dropna(inplace=True)

    # Normalize features
    feature_scaler_path = processed_path.replace('.parquet', '_feature_scaler.pkl')
    os.makedirs(os.path.dirname(feature_scaler_path), exist_ok=True)
    feature_scaler = StandardScaler()
    df[feature_cols] = feature_scaler.fit_transform(df[feature_cols])
    joblib.dump(feature_scaler, feature_scaler_path)

    # Normalize target
    target_scaler_path = processed_path.replace('.parquet', '_target_scaler.pkl')
    target_scaler = StandardScaler()
    df['scaled_target'] = target_scaler.fit_transform(df[['target']]).ravel()
    joblib.dump(target_scaler, target_scaler_path)

    # Save processed dataframe
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_parquet(processed_path)

    print(f"Preprocessed {len(df)} samples. Saved to {processed_path}")
    print(f"Scalers saved to {feature_scaler_path} and {target_scaler_path}")

if __name__ == "__main__":
    preprocess_data()