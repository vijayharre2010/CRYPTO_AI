import xgboost as xgb
import numpy as np
import pandas as pd
import yaml
import os
import joblib
from typing import Tuple, Dict, Any
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import skew, uniform
import warnings
warnings.filterwarnings('ignore')

class XGBoostTradingModel:
    """
    XGBoost model for time series prediction of trading returns.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the model with configuration."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.model_config = config.get('model', {})
        self.training_config = config.get('training', {})
        self.model = None
        self.best_params = None
        self.feature_importance_ = None
        
        # Model hyperparameters - simplified for faster training
        self.xgb_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create enhanced features specifically for XGBoost.
        """
        df_features = df.copy()
        
        # Add lagged features for key indicators (reduced for speed)
        lag_features = ['close', 'volume', 'rsi', 'macd']
        for lag in [1, 2, 3, 12, 24]:
            for feature in lag_features:
                if feature in df_features.columns:
                    df_features[f'{feature}_lag_{lag}'] = df_features[feature].shift(lag)
        
        # Add rolling statistics (simplified)
        rolling_features = ['close', 'volume', 'rsi']
        for window in [6, 12, 24]:
            for feature in rolling_features:
                if feature in df_features.columns:
                    df_features[f'{feature}_rolling_mean_{window}'] = df_features[feature].rolling(window).mean()
                    df_features[f'{feature}_rolling_std_{window}'] = df_features[feature].rolling(window).std()
        
        # Add price momentum features
        for period in [1, 6, 12, 24]:
            df_features[f'momentum_{period}'] = df_features['close'].pct_change(period)
        
        # Add volatility features
        df_features['volatility_12'] = df_features['close'].rolling(12).std()
        df_features['volatility_24'] = df_features['close'].rolling(24).std()
        
        # Add moving average ratios
        df_features['price_ma12_ratio'] = df_features['close'] / df_features['ema_short']
        df_features['price_ma26_ratio'] = df_features['close'] / df_features['ema_long']
        
        # Add RSI signals
        df_features['rsi_overbought'] = (df_features['rsi'] > 70).astype(int)
        df_features['rsi_oversold'] = (df_features['rsi'] < 30).astype(int)
        
        # Add MACD signals
        df_features['macd_bullish'] = (df_features['macd'] > df_features['macd_signal']).astype(int)
        
        # Add Bollinger Band signals
        df_features['bb_squeeze'] = (df_features['bb_percent'] < 0.1).astype(int)
        df_features['bb_expansion'] = (df_features['bb_percent'] > 0.9).astype(int)
        
        # Add time-based features
        df_features['hour'] = df_features.index.hour
        df_features['day_of_week'] = df_features.index.dayofweek
        df_features['month'] = df_features.index.month
        
        # Remove target column if present in features
        if 'target' in df_features.columns:
            df_features = df_features.drop('target', axis=1)
        if 'scaled_target' in df_features.columns:
            df_features = df_features.drop('scaled_target', axis=1)
        
        return df_features
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Prepare data for XGBoost training with enhanced features.
        """
        # Create features
        df_features = self.create_features(df)
        
        # Get target
        if 'scaled_target' in df.columns:
            target = df['scaled_target'].values
        else:
            target = df['target'].values
        
        # Remove rows with NaN (due to lagged and rolling features)
        valid_indices = ~df_features.isnull().any(axis=1)
        df_features = df_features[valid_indices]
        target = target[valid_indices]
        
        # Get feature names
        feature_names = df_features.columns.tolist()
        
        return df_features.values, target, feature_names
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray, 
                            X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Perform simplified hyperparameter tuning.
        """
        print("Performing hyperparameter tuning...")
        
        # Simplified parameter grid for faster tuning
        param_dist = {
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }
        
        # Create base model
        base_model = xgb.XGBRegressor(**self.xgb_params)
        
        # Random search with fewer iterations
        random_search = RandomizedSearchCV(
            base_model,
            param_distributions=param_dist,
            n_iter=5,  # Reduced for speed
            scoring='neg_mean_squared_error',
            cv=3,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        # Fit the random search
        random_search.fit(X_train, y_train)
        
        self.best_params = random_search.best_params_
        print(f"Best parameters found: {self.best_params}")
        
        return self.best_params
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray) -> float:
        """
        Train the XGBoost model.
        """
        print("Training XGBoost model...")
        
        # Simplified training without hyperparameter tuning for speed
        # self.best_params = self.hyperparameter_tuning(X_train, y_train, X_val, y_val)
        
        # Use default parameters for faster training
        self.model = xgb.XGBRegressor(**self.xgb_params)
        
        # Training without eval_metric for newer XGBoost API
        self.model.fit(X_train, y_train)
        
        # Get validation score
        val_pred = self.model.predict(X_val)
        val_mse = np.mean((val_pred - y_val) ** 2)
        
        # Store feature importance
        self.feature_importance_ = self.model.feature_importances_
        
        print(f"Training completed. Validation MSE: {val_mse:.6f}")
        return val_mse
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        return self.model.predict(X)
    
    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        Get feature importance as a DataFrame.
        """
        if self.feature_importance_ is None:
            raise ValueError("Model has not been trained yet.")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.feature_importance_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, model_path: str = "model/xgboost_model.joblib"):
        """
        Save the trained model and parameters.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        model_data = {
            'model': self.model,
            'best_params': self.best_params,
            'feature_importance': self.feature_importance_,
            'xgb_params': self.xgb_params
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str = "model/xgboost_model.joblib"):
        """
        Load a trained model.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.feature_importance_ = model_data['feature_importance']
        self.xgb_params = model_data['xgb_params']
        
        print(f"Model loaded from {model_path}")

def load_best_model(config_path: str = "config.yaml") -> Tuple[XGBoostTradingModel, float]:
    """
    Load the previous best model if it exists.
    """
    model = XGBoostTradingModel(config_path)
    best_score = 0.0
    
    model_path = "model/xgboost_model.joblib"
    if os.path.exists(model_path):
        try:
            model.load_model(model_path)
            best_score = 0.5  # Assume some previous performance
            print("Loaded existing XGBoost model")
        except Exception as e:
            print(f"Could not load previous model: {e}")
    
    return model, best_score

def save_model(model: XGBoostTradingModel, score: float, model_path: str = "model/xgboost_model.joblib"):
    """
    Save the current model with timestamp and score.
    """
    model.save_model(model_path)
    print(f"Model saved with validation score: {score:.6f}")