from __future__ import annotations
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def read_watchlist(path: str | Path) -> list[str]:
    path = Path(path)
    tickers = []

    for line in path.read_text().splitlines():
        t = line.strip().upper()

        if not t or t.startswith('#'):
            continue

        tickers.append(t)

    # De-dupe while preserving order
    seen = set()
    out = []

    for t in tickers:
        if t not in seen:
            out.append(t)
            seen.add(t)
        
    return out


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Accepts common schema + Barchart exports
    Standard output: date, open, high, low, close, volume
    Returns standardized schema with data as `datetime64[ns]
    and sorted ascending
    '''
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {
        'time': 'date',
        'datetime': 'date',
        'timestamp': 'date',
        'latest': 'close',      # Barchart uses Latest as close
        'last': 'close',
        'close/last': 'close',
        'adj close': 'adj_close',
        'adjclose': 'adj_close',
        'vol': 'volume'
    }

    df = df.rename(columns = rename_map)

    required = {'date', 'open', 'high', 'low', 'close', 'volume'}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f'Missing required columns: {missing}. Found: {sorted(df.columns)}')
    
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)

    for c in ['open', 'high', 'low', 'close']:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df['volume'] = pd.to_numeric(df['volume'], errors='coerce').astype('float')

    df = df.dropna(subset=['date', 'open', 'high', 'low', 'close', 'volume'])
    df = df.sort_values('date').drop_duplicates(subset=['date'], keep='last')

    return df[['date', 'open', 'high', 'low', 'close', 'volume']]
