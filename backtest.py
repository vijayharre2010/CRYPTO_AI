import os
import yaml
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from backtesting import Backtest, Strategy
from model.xgboost_model import XGBoostTradingModel, load_best_model
from utils.metrics import sharpe_ratio, max_drawdown, sortino_ratio

class XGBoostStrategy(Strategy):
    """
    Strategy using the XGBoost model predictions for trading decisions.
    """
    def init(self):
        # Load model
        self.model = XGBoostTradingModel()
        self.model.load_model("model/xgboost_model.joblib")
        
        # Load config
        with open('config.yaml', 'r') as f:
            self.config = yaml.safe_load(f)
        
        processed_path = self.config['data']['path_processed']
        self.feature_scaler = joblib.load(processed_path.replace('.parquet', '_feature_scaler.pkl'))
        self.target_scaler = joblib.load(processed_path.replace('.parquet', '_target_scaler.pkl'))
        
        self.prediction_threshold = 0.001  # Minimum predicted return to trade
        
    def next(self):
        # Get current data
        current_data = self.data.df.iloc[-1]
        
        # Create feature vector for prediction
        try:
            # Get current OHLCV (use capitalized column names from backtesting data)
            ohlcv = {
                'open': current_data['Open'],
                'high': current_data['High'],
                'low': current_data['Low'],
                'close': current_data['Close'],
                'volume': current_data['Volume']
            }
            
            # Add technical indicators (must match preprocess)
            from utils.indicators import add_technical_indicators
            
            # Create a single-row DataFrame for indicators
            feature_df = pd.DataFrame([ohlcv])
            feature_df.index = [self.data.index[-1]]  # Set the current timestamp
            
            # Add technical indicators
            feature_df = add_technical_indicators(feature_df)
            
            # Add time features
            feature_df['hour_sin'] = np.sin(2 * np.pi * feature_df.index.hour / 24.0)
            feature_df['hour_cos'] = np.cos(2 * np.pi * feature_df.index.hour / 24.0)
            feature_df['dayofweek_sin'] = np.sin(2 * np.pi * feature_df.index.dayofweek / 7.0)
            feature_df['dayofweek_cos'] = np.cos(2 * np.pi * feature_df.index.dayofweek / 7.0)
            
            # Feature columns (same as train.py)
            feature_cols = [
                'open', 'high', 'low', 'close', 'volume',
                'rsi', 'macd', 'macd_signal', 'macd_histogram',
                'bb_upper', 'bb_middle', 'bb_lower', 'bb_percent',
                'ema_short', 'ema_long',
                'hour_sin', 'hour_cos', 'dayofweek_sin', 'dayofweek_cos'
            ]
            
            X = feature_df[feature_cols].values.astype(np.float32)
            X_scaled = self.feature_scaler.transform(X)
            
            # Make prediction
            pred_scaled = self.model.predict(X_scaled)[0]
            
            # Convert back to actual return
            pred_return = self.target_scaler.inverse_transform([[pred_scaled]])[0][0]
            
            # Trading logic
            if pred_return > self.prediction_threshold:
                # Strong positive signal - go long
                if not self.position:
                    self.buy()
            elif pred_return < -self.prediction_threshold:
                # Strong negative signal - go short (if position exists, close it)
                if self.position:
                    self.position.close()
            else:
                # Neutral signal - close any position
                if self.position:
                    self.position.close()
                    
        except Exception as e:
            # If prediction fails, close any position (risk management)
            if self.position:
                self.position.close()

def run_backtest():
    """
    Run backtest using the latest trained XGBoost model.
    """
    print("Loading data and running backtest...")
    
    # Check if model exists
    if not os.path.exists("model/xgboost_model.joblib"):
        print("Error: No trained XGBoost model found. Please run train.py first.")
        return
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    backtest_config = config['backtest']
    
    # Load processed data
    processed_path = config['data']['path_processed']
    df = pd.read_parquet(processed_path)
    
    # Create Backtesting.py data format with proper column names
    df_bt = df[['open', 'high', 'low', 'close', 'volume']].copy()
    df_bt.columns = ['Open', 'High', 'Low', 'Close', 'Volume']  # Capitalize for backtesting library
    
    # Initialize backtest with proper margin handling
    bt = Backtest(
        df_bt,
        XGBoostStrategy,
        cash=float(backtest_config['cash']),
        commission=float(backtest_config['commission']),
        margin=float(backtest_config['margin']),
        exclusive_orders=True
    )
    
    # Run backtest
    print("Running backtest...")
    results = bt.run()
    
    # Print results
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    
    # Extract key metrics
    returns = results['Returns']
    total_return = results['Return [%]']
    sharpe = sharpe_ratio(returns) if len(returns) > 1 else 0
    max_dd = max_drawdown(returns) * 100
    sortino = sortino_ratio(returns) if len(returns) > 1 else 0
    win_rate = (returns > 0).sum() / len(returns) * 100 if len(returns) > 0 else 0
    
    print(f"Total Return: {total_return:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.3f}")
    print(f"Sortino Ratio: {sortino:.3f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Total Trades: {results['Trades']}")
    print(f"Avg Trade: {results['Avg Trade [%]']:.2f}%")
    print(f"Win Rate: {results['Win Rate [%]']:.1f}%")
    print(f"Best Trade: {results['Best Trade [%]']:.2f}%")
    print(f"Worst Trade: {results['Worst Trade [%]']:.2f}%")
    print(f"Consecutive Wins: {results['Consecutive Wins']}")
    print(f"Consecutive Losses: {results['Consecutive Losses']}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Save equity curve
    if hasattr(results, '_trades') and results['_trades'] is not None:
        equity_curve = results['_trades']['EquityPct']
        equity_curve.to_csv(f'results/equity_curve_{timestamp}.csv', header=True)
    
    # Save full statistics
    with open(f'results/backtest_stats_{timestamp}.txt', 'w') as f:
        f.write("XGBoost MODEL BACKTEST RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Total Return: {total_return:.2f}%\n")
        f.write(f"Sharpe Ratio: {sharpe:.3f}\n")
        f.write(f"Sortino Ratio: {sortino:.3f}\n")
        f.write(f"Max Drawdown: {max_dd:.2f}%\n")
        f.write(f"Win Rate: {win_rate:.1f}%\n")
        f.write(f"Total Trades: {results['Trades']}\n")
        f.write(f"Avg Trade: {results['Avg Trade [%]']:.2f}%\n")
        f.write(f"Best Trade: {results['Best Trade [%]']:.2f}%\n")
        f.write(f"Worst Trade: {results['Worst Trade [%]']:.2f}%\n")
        f.write(f"Consecutive Wins: {results['Consecutive Wins']}\n")
        f.write(f"Consecutive Losses: {results['Consecutive Losses']}\n")
        
        # Additional statistics if available
        if hasattr(results, '_trades') and results['_trades'] is not None:
            f.write(f"Max Consecutive Wins: {results['_trades']['ConsecutiveWins'].max()}\n")
            f.write(f"Max Consecutive Losses: {results['_trades']['ConsecutiveLosses'].max()}\n")
    
    # Plot and save equity curve
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(results.index, results['Equity'])
    plt.title('Equity Curve - XGBoost Strategy')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value')
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(results.index, returns)
    plt.title('Returns')
    plt.xlabel('Date')
    plt.ylabel('Returns')
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    # Drawdown
    equity = (1 + returns).cumprod()
    running_max = equity.expanding(min_periods=1).max()
    drawdown = (equity - running_max) / running_max * 100
    plt.fill_between(drawdown.index, drawdown, 0, alpha=0.3, color='red')
    plt.plot(drawdown.index, drawdown, color='red')
    plt.title('Drawdown (%)')
    plt.xlabel('Date')
    plt.ylabel('Drawdown %')
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    # Monthly returns heatmap
    monthly_returns = returns.resample('M').sum() * 100
    monthly_returns_df = monthly_returns.to_frame()
    monthly_returns_df['Year'] = monthly_returns_df.index.year
    monthly_returns_df['Month'] = monthly_returns_df.index.month
    pivot = monthly_returns_df.pivot(index='Year', columns='Month', values=0)
    
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn', center=0)
    plt.title('Monthly Returns (%)')
    plt.xlabel('Month')
    plt.ylabel('Year')
    
    plt.tight_layout()
    plt.savefig(f'results/backtest_analysis_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot strategy statistics
    bt.plot(filename=f'results/strategy_plot_{timestamp}.png', plot_drawdown=True)
    
    print(f"\nResults saved to results/ directory")
    print(f"- Statistics: results/backtest_stats_{timestamp}.txt")
    if hasattr(results, '_trades') and results['_trades'] is not None:
        print(f"- Equity curve: results/equity_curve_{timestamp}.csv")
    print(f"- Analysis plots: results/backtest_analysis_{timestamp}.png")
    print(f"- Strategy plot: results/strategy_plot_{timestamp}.png")

if __name__ == "__main__":
    run_backtest()