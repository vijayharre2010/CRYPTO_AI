import ccxt
import pandas as pd
import yaml
from datetime import datetime
import os
from tqdm import tqdm

def download_eth_data():
    """
    Download historical ETH/USDT data from Binance using ccxt.
    """
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)['data']

    symbol = config['symbol']
    timeframe = config['timeframe']
    exchange_name = config['exchange']
    start_date = config['start_date']
    path_raw = config['path_raw']

    # ccxt uses lowercase exchange names
    exchange_class = getattr(ccxt, exchange_name.lower())
    exchange = exchange_class({
        'rateLimit': 1200,
    })

    since = exchange.parse8601(start_date + 'T00:00:00Z')
    all_ohlcv = []
    pbar = tqdm(desc="Downloading data")

    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv += ohlcv
        since = ohlcv[-1][0] + 1
        pbar.update(len(ohlcv))
        if len(ohlcv) < 1000:
            break

    pbar.close()

    if all_ohlcv:
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)
        os.makedirs(os.path.dirname(path_raw), exist_ok=True)
        df.to_csv(path_raw, index=True)
        print(f"Downloaded and saved {len(df):,} 1h candles from {df.index[0]} to {df.index[-1]} to {path_raw}")
    else:
        print("No data downloaded.")

if __name__ == "__main__":
    download_eth_data()