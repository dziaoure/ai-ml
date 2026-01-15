from __future__ import annotations
from pathlib import Path
import pandas as pd

from src.utils import PROJECT_ROOT, ensure_dir

RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'


def build_panel(min_rows_per_ticker: int = 30) -> pd.DataFrame:
    '''
    Loads all `data/raw/*.parquet` and returns a merged panel:
    columns: date, ticker, open, high, low, close, volumne
    Filters out tickers with two few rows
    '''
    files = sorted(RAW_DIR.glob('*.parquet'))

    if not files:
        raise FileNotFoundError(f'NO parque files found in {RAW_DIR}')
    
    frames = []

    for fp in files:
        ticker = fp.stem.upper()
        df = pd.read_parquet(fp)

        if len(df) < min_rows_per_ticker:
            continue

        df = df.copy()
        df['ticker'] = ticker
        frames.append(df)

    if not frames:
        raise ValueError('No tickers met `min_rows_per_ticker` threshold.')

    panel = pd.concat(frames, ignore_index=True)
    panel['date'] = pd.to_datetime(panel['date']).dt.tz_localize(None)

    # Enforece schme + ordering
    panel = panel[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']]
    panel = panel.sort_values(['ticker', 'date']).drop_duplicates(subset=['ticker', 'date'], keep='last')

    return panel


def main():
    ensure_dir(PROCESSED_DIR)
    panel = build_panel(min_rows_per_ticker=30)
    out_path = PROCESSED_DIR / 'panel.parquet'
    panel.to_parquet(out_path, index=False)
    print(f'Saved: {out_path} rows={len(panel):,} tickers={panel["ticker"].nunique()}')


if __name__ == '__main__':
    main()