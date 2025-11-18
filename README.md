# AI-Powered Ethereum Trading Bot

A sophisticated cryptocurrency trading bot that uses PyTorch Transformers to predict ETH/USDT price movements and execute automated trading strategies.

## 🚀 Project Overview

This project implements a state-of-the-art AI trading system with the following key features:

- **Transformer-based Architecture**: Uses a custom Transformer encoder for sequence-to-sequence prediction
- **Incremental Learning**: Automatically fine-tunes previous model checkpoints, never training from scratch
- **Professional Backtesting**: Rigorous out-of-sample testing with realistic trading conditions
- **Comprehensive Features**: Technical indicators, time features, and proper normalization
- **Performance Tracking**: Versioned logging and detailed performance metrics

## 📁 Project Structure

```
cryptoai/
├── requirements.txt                 # Dependencies
├── config.yaml                     # Configuration settings
├── data/
│   ├── download_data.py           # Data fetching from Binance
│   └── preprocess.py              # Feature engineering & preprocessing
├── utils/
│   ├── indicators.py              # Technical indicator calculations
│   └── metrics.py                 # Performance metrics (Sharpe, etc.)
├── model/
│   └── transformer_model.py       # Transformer architecture & model management
├── train.py                       # Training script with incremental learning
├── backtest.py                    # Backtesting with Backtesting.py
└── README.md                      # This file
```

## 🛠 Installation

1. **Clone and install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Ensure you have a Python environment with:**
   - Python 3.8+
   - PyTorch 2.1.0+
   - CUDA support (recommended) or CPU fallback

## 📊 Data Pipeline

### Step 1: Download Historical Data

Download 5+ years of ETH/USDT 1-hour data from Binance:

```bash
python data/download_data.py
```

**What this does:**
- Fetches historical ETH/USDT 1-hour candles from Binance
- Downloads data from 2019-01-01 to present
- Saves raw data to `data/raw/ethusdt_1h.csv`
- Handles rate limits and large data requests automatically

### Step 2: Preprocess Data

Engineer features and prepare training data:

```bash
python data/preprocess.py
```

**What this does:**
- Adds technical indicators: RSI, MACD, Bollinger Bands, EMAs
- Creates time features (hour/day cycles)
- Normalizes all features using StandardScaler
- Creates target variable (next hour returns)
- Saves processed data to `data/processed/ethusdt_1h_processed.parquet`
- Saves scalers for inference

## 🤖 Model Training

### First Time Training

Run initial training (starts from scratch, no checkpoints exist):

```bash
python train.py
```

**What happens:**
- Loads processed data and creates train/validation/test splits
- Initializes new Transformer model
- Trains for up to 100 epochs with early stopping
- Validates using Sharpe ratio metric
- Saves best model to `checkpoints/` directory
- First checkpoint: `trading_transformer_YYYYMMDD_HHMMSS_sharpe_X.XXX.pth`

### Continuing Training (Incremental Learning)

Run training again with new data - **automatically loads and fine-tunes the previous best model**:

```bash
python train.py
```

**Key Features:**
- **Never trains from scratch**: Automatically loads the highest Sharpe ratio checkpoint
- **Continuous improvement**: Model gets better with each training run
- **Incremental learning**: Builds upon previous knowledge
- **Smart checkpointing**: Saves with timestamp and performance metrics
- **Early stopping**: Prevents overfitting

**Model improvements over time:**
- First training run: Baseline performance
- Second run: Fine-tunes on more recent data
- Third+ run: Progressive improvement as more data accumulates

## 📈 Backtesting

### Run Comprehensive Backtest

Test the latest trained model on out-of-sample data:

```bash
python backtest.py
```

**What this does:**
- Loads the latest trained model (highest Sharpe ratio)
- Runs rigorous backtesting on test data
- Uses realistic trading conditions (commission, slippage, leverage)
- Generates comprehensive performance analysis
- Creates detailed reports and visualizations

**Outputs:**
- **Console**: Key performance metrics
- `results/backtest_stats_YYYYMMDD_HHMMSS.txt`: Detailed statistics
- `results/equity_curve_YYYYMMDD_HHMMSS.csv`: Equity curve data
- `results/backtest_analysis_YYYYMMDD_HHMMSS.png`: Performance plots
- `results/strategy_plot_YYYYMMDD_HHMMSS.png`: Strategy visualization

### Performance Metrics

Key metrics evaluated during backtesting:

- **Total Return**: Overall portfolio performance
- **Sharpe Ratio**: Risk-adjusted returns
- **Sortino Ratio**: Downside risk consideration
- **Max Drawdown**: Maximum peak-to-trough decline
- **Win Rate**: Percentage of profitable trades
- **Average Trade**: Mean return per trade

## ⚙️ Configuration

Edit `config.yaml` to customize:

```yaml
model:
  context_length: 168        # Use 1 week of 1h data (168 hours)
  prediction_length: 1       # Predict next 1 hour return
  d_model: 512              # Transformer model size
  num_attention_heads: 8     # Attention heads
  num_hidden_layers: 6      # Transformer layers

training:
  batch_size: 32
  learning_rate: 1e-4
  max_epochs: 100
  early_stopping_patience: 10

backtest:
  commission: 0.0004        # 0.04% per trade
  slippage: 0.0005         # 0.05% slippage
  leverage: 5.0            # 5x leverage
  cash: 100000             # Starting capital
```

## 🎯 Model Architecture

### Transformer Design

- **Input**: 168-hour sequences with 19 features
- **Architecture**: Transformer encoder with positional encoding
- **Output**: Next hour return prediction (regression)
- **Features**: OHLCV + technical indicators + time features
- **Normalization**: StandardScaler preprocessing

### Features Used

**Price Data:**
- Open, High, Low, Close, Volume

**Technical Indicators:**
- RSI (14-period)
- MACD (12,26,9) + histogram
- Bollinger Bands (20,2) + percentage
- EMA (12, 26-period)

**Time Features:**
- Hour of day (sin/cos encoding)
- Day of week (sin/cos encoding)

## 🔄 Incremental Learning Process

### How It Works

1. **First Training Run:**
   - No checkpoint exists → initializes new model
   - Trains on all available data
   - Saves best model with Sharpe ratio in filename

2. **Subsequent Training Runs:**
   - Automatically finds highest Sharpe checkpoint
   - Loads model weights and continues training
   - Builds upon previous knowledge
   - Saves new checkpoint if performance improves

3. **Continuous Improvement:**
   - Each run refines the model
   - New data gets incorporated gradually
   - Prevents catastrophic forgetting
   - Maintains performance on historical patterns

### Best Practices

- **Run training regularly**: As new data arrives
- **Monitor Sharpe ratio**: Track improvement over time
- **Check for overfitting**: Ensure validation metrics stay strong
- **Backup checkpoints**: Keep multiple good checkpoints
- **Update data**: Use most recent preprocessing

## 🚨 Important Notes

### Data Requirements

- **Minimum**: 2-3 years of data for initial training
- **Recommended**: 5+ years for robust model
- **Update frequency**: New data every hour
- **Timeframe**: Optimized for 1-hour data (works with 4h too)

### Model Improvement

- **Not guaranteed**: Market conditions change
- **Historical bias**: Past performance ≠ future results
- **Risk management**: Always use proper position sizing
- **Overfitting risk**: Monitor validation metrics carefully

### Deployment Considerations

- **Paper trading first**: Test thoroughly before live trading
- **API rate limits**: Respect exchange rate limits
- **Latency**: Optimize for fast execution
- **Fail-safes**: Implement stop-losses and position limits

## 🔧 Troubleshooting

### Common Issues

**Import Errors:**
- Ensure all dependencies are installed
- Check Python version compatibility

**CUDA Out of Memory:**
- Reduce batch_size in config.yaml
- Use CPU if necessary (slower)

**No Data Downloaded:**
- Check internet connection
- Verify Binance API access
- Try different date ranges

**Poor Performance:**
- Check data quality
- Adjust hyperparameters
- Increase training data
- Ensure proper preprocessing

### Performance Tips

- **Use GPU**: Significantly faster training
- **Batch size**: Balance memory and speed
- **Learning rate**: Start with default, adjust if needed
- **Early stopping**: Prevents overfitting

## 📚 Technical Details

### Loss Function
- Mean Squared Error (MSE) for regression
- Targets normalized using StandardScaler

### Validation Strategy
- Time-based splits: 75% train, 15% validation, 10% test
- No look-ahead bias
- Out-of-sample testing required

### Model Selection
- Best model chosen by validation Sharpe ratio
- Saves checkpoint only if Sharpe improves
- Continuous improvement tracking

---

## ⚠️ Risk Disclaimer

This software is for educational and research purposes only. Cryptocurrency trading involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results. Always conduct your own research and consider consulting with a financial advisor before making investment decisions.

The authors are not responsible for any financial losses incurred through the use of this software.