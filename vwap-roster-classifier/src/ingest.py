from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from src.utils import PROJECT_ROOT, ensure_dir, read_watchlist, normalize_ohlcv

RAW_DIR = PROJECT_ROOT / 'data' / 'raw'


@dataclass
class IngestResult:
    ticker: str
    rows_before: int
    rows_after: int
    path: Path


def download_daily_bars_stub(ticker: str) -> pd.DataFrame:
    '''
    MVP: Stub. Two supported flows:
        A) Manual CSV drop. Place file at `data/raw_manual/{TICKER}.csv
        B) Later: replace this function with an automated downloader (API/source)

    CSV must contain the following columns: date, open, high, low, close, volume
    '''
    manual_dir = PROJECT_ROOT / 'data' / 'raw_manual'
    p = manual_dir / f'{ticker}.csv'

    if not p.exists():
        raise FileNotFoundError(
            f'Missing manual file for ticker {ticker}: {p}\n'
            f'Create it from source (e.g. Barchart download) with the following columns: '
            f'data, open, high, low, close, volume'
        )
    
    df = pd.read_csv(p)
    return df


def upsert_raw(ticker: str, df_new: pd.DataFrame) -> IngestResult:
    ensure_dir(RAW_DIR)
    out_path = RAW_DIR / f'{ticker}.parquet'

    df_new = normalize_ohlcv(df_new)
    rows_before = 0

    if out_path.exists():
        df_old = pd.read_parquet(out_path)
        df_old = normalize_ohlcv(df_old)
        rows_before = len(df_old)
        df = pd.concat([df_old, df_new], ignore_index=True)
        df = normalize_ohlcv(df)
    else:
        df = df_new

    df.to_parquet(out_path, index=False)

    return IngestResult(
        ticker=ticker, 
        rows_before=rows_before, 
        rows_after=len(df), 
        path=out_path
    )


def ingest_watchlist(watchlist_path: str | Path = 'watchlist.txt') -> list[IngestResult]:
    tickers = read_watchlist(watchlist_path)
    results: list[IngestResult] = []

    for t in tickers:
        df_new = download_daily_bars_stub(t)
        results.append(upsert_raw(t, df_new))

    return results


if __name__ == '__main__':
    # Usage: python -m src.ingest
    ensure_dir(PROJECT_ROOT / 'data' / 'raw_manual')
    results = ingest_watchlist()
    print('\nIngestion Summary:')

    for r in results:
        delta = r.rows_after - r.rows_before
        print(f'{r.ticker:6s} {r.rows_before:5d} -> {r.rows_after:5d} (+{delta:4d}) {r.path}')
    




