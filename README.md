# Binance Klines Yearly HF Updater

Daily automatic fetch of Binance spot klines (3m, 5m, 10m resampled, 30m) from `https://data-api.binance.vision` and upload as compressed Parquet (zstd) partitioned by year/symbol/interval to Hugging Face dataset.

## Structure
```
data/
  2025/
    BTCUSDT/
      3m.parquet
      5m.parquet
      10m.parquet
      30m.parquet
    ...
  2026/
    ...
```

## Setup
1. Create HF dataset repo (auto-created by script): `puito123/binance-klines-yearly`
2. Add GitHub secret `HF_TOKEN` = your Hugging Face token (write access).
3. Workflow runs daily at 02:00 UTC, or manual via Actions tab.

## Notes
- 10m is not a native Binance interval; derived by resampling 5m candles.
- Fetches last 3 days each run and appends/dedups to yearly files.
- For full historical backfill, run the script manually with larger LOOKBACK or separate bulk download from data.binance.vision.
- Symbols configurable in `update_klines.py`.

## Local run
```bash
export HF_TOKEN=hf_xxx
python update_klines.py
```
