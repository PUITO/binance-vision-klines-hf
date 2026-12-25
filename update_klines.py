#!/usr/bin/env python3
"""
Daily updater for Binance klines from data-api.binance.vision
Intervals: 3m, 5m, 10m (resampled from 5m), 30m
Stored by year as compressed Parquet on Hugging Face dataset.
"""

import os
import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

# Config
HF_TOKEN = os.getenv("HF_TOKEN")
HF_REPO_ID = os.getenv("HF_REPO_ID", "puito123/binance-klines-yearly")  # user/dataset
BASE_URL = "https://data-api.binance.vision/api/v3/klines"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]  # extend as needed
INTERVALS = ["3m", "5m", "30m"]  # 10m is derived
CHUNK_LIMIT = 1000
LOOKBACK_DAYS = 3  # fetch recent days to ensure no gaps

def get_interval_ms(interval: str) -> int:
    unit = interval[-1]
    val = int(interval[:-1])
    if unit == "m":
        return val * 60 * 1000
    elif unit == "h":
        return val * 3600 * 1000
    elif unit == "d":
        return val * 86400 * 1000
    raise ValueError(f"Unknown interval: {interval}")

def fetch_klines(symbol: str, interval: str, start_ts: int, end_ts: int) -> pd.DataFrame:
    """Fetch klines with pagination."""
    all_data = []
    current_start = start_ts
    interval_ms = get_interval_ms(interval)
    while current_start < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ts,
            "limit": CHUNK_LIMIT,
        }
        try:
            resp = requests.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_data.extend(data)
            # Next start after last open time
            last_open = data[-1][0]
            current_start = last_open + interval_ms
            if len(data) < CHUNK_LIMIT:
                break
            time.sleep(0.2)  # polite
        except Exception as e:
            print(f"Error fetching {symbol} {interval}: {e}")
            break
    if not all_data:
        return pd.DataFrame()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
    ]
    df = pd.DataFrame(all_data, columns=cols)
    # Convert types
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df["trades"] = df["trades"].astype("int64")
    df = df.drop(columns=["ignore"])
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df

def resample_to_10m(df_5m: pd.DataFrame) -> pd.DataFrame:
    if df_5m.empty:
        return df_5m
    df = df_5m.set_index("open_time")
    # Resample OHLCV
    ohlc = df.resample("10min").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "quote_volume": "sum",
        "trades": "sum",
        "taker_buy_base": "sum",
        "taker_buy_quote": "sum",
    }).dropna(subset=["open"])
    ohlc["close_time"] = ohlc.index + pd.Timedelta(minutes=10) - pd.Timedelta(milliseconds=1)
    ohlc = ohlc.reset_index()
    return ohlc

def get_year_file_path(year: int, symbol: str, interval: str) -> str:
    return f"data/{year}/{symbol}/{interval}.parquet"

def load_existing(api: HfApi, repo_id: str, year: int, symbol: str, interval: str) -> pd.DataFrame:
    path = get_year_file_path(year, symbol, interval)
    try:
        local = hf_hub_download(repo_id=repo_id, filename=path, repo_type="dataset", token=HF_TOKEN)
        df = pd.read_parquet(local)
        return df
    except (HfHubHTTPError, Exception):
        return pd.DataFrame()

def save_and_upload(api: HfApi, repo_id: str, df: pd.DataFrame, year: int, symbol: str, interval: str):
    if df.empty:
        return
    path = get_year_file_path(year, symbol, interval)
    local_path = f"/tmp/{symbol}_{interval}_{year}.parquet"
    # Optimize: use zstd compression, sorted
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"])
    df.to_parquet(local_path, compression="zstd", index=False)
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=path,
        repo_id=repo_id,
        repo_type="dataset",
        token=HF_TOKEN,
        commit_message=f"Update {symbol} {interval} {year}",
    )
    print(f"Uploaded {path} ({len(df)} rows)")

def ensure_dataset_repo(api: HfApi, repo_id: str):
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
        print(f"Dataset repo ensured: {repo_id}")
    except Exception as e:
        print(f"Repo create/check: {e}")

def main():
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN env var required")
    api = HfApi(token=HF_TOKEN)
    ensure_dataset_repo(api, HF_REPO_ID)

    now = datetime.now(timezone.utc)
    end_ts = int(now.timestamp() * 1000)
    start_dt = now - timedelta(days=LOOKBACK_DAYS)
    start_ts = int(start_dt.timestamp() * 1000)
    current_year = now.year

    for symbol in SYMBOLS:
        for interval in INTERVALS:
            print(f"Processing {symbol} {interval}")
            df_new = fetch_klines(symbol, interval, start_ts, end_ts)
            if df_new.empty:
                continue
            # Handle years (could span)
            years = df_new["open_time"].dt.year.unique()
            for year in years:
                df_year_new = df_new[df_new["open_time"].dt.year == year]
                existing = load_existing(api, HF_REPO_ID, year, symbol, interval)
                if not existing.empty:
                    combined = pd.concat([existing, df_year_new], ignore_index=True)
                    combined = combined.drop_duplicates(subset=["open_time"]).sort_values("open_time")
                else:
                    combined = df_year_new
                save_and_upload(api, HF_REPO_ID, combined, year, symbol, interval)

        # 10m from 5m
        print(f"Processing {symbol} 10m (resampled)")
        df_5m = fetch_klines(symbol, "5m", start_ts, end_ts)
        if not df_5m.empty:
            df_10m = resample_to_10m(df_5m)
            years = df_10m["open_time"].dt.year.unique()
            for year in years:
                df_year_new = df_10m[df_10m["open_time"].dt.year == year]
                existing = load_existing(api, HF_REPO_ID, year, symbol, "10m")
                if not existing.empty:
                    combined = pd.concat([existing, df_year_new], ignore_index=True)
                    combined = combined.drop_duplicates(subset=["open_time"]).sort_values("open_time")
                else:
                    combined = df_year_new
                save_and_upload(api, HF_REPO_ID, combined, year, symbol, "10m")

    print("Update complete.")

if __name__ == "__main__":
    main()
