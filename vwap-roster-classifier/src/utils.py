from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np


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
        # date variants
        'time': 'date',
        'datetime': 'date',
        'timestamp': 'date',
        'date': 'date',

        # close variants
        'latest': 'close',        # Barchart
        'last': 'close',
        'close/last': 'close',    # Nasdaq
        'close last': 'close',

        # volume variants
        'vol': 'volume',
        'volume': 'volume',

        # adjusted close (optional)
        'adj close': 'adj_close',
        'adjclose': 'adj_close'
    }

    df = df.rename(columns = rename_map)

    required = {'date', 'open', 'high', 'low', 'close', 'volume'}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f'Missing required columns: {missing}. Found: {sorted(df.columns)}')
    
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)

    # Clwan numeric strings like "$13.45" or "10,705,200"
    def __clean_numeric(s: pd.Series) -> pd.Series:
        # Convert to strings, strip currency symbols, commas, percent, plus signs, etc.
        s = s.astype(str).str.strip()
        s = s.str.replace(",", "", regex=False)
        s = s.str.replace("$", "", regex=False)
        s = s.str.replace("%", "", regex=False)
        s = s.str.replace("+", "", regex=False)

        # Handle blanks and non-values
        s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "--": np.nan, "N/A": np.nan})

        return pd.to_numeric(s, errors="coerce")

    for c in ['open', 'high', 'low', 'close']:
        df[c] = __clean_numeric(df[c])

    # Drop bad rows
    #df['volume'] = pd.to_numeric(df['volume'], errors='coerce').astype('float')
    df = df.dropna(subset=['date', 'open', 'high', 'low', 'close', 'volume'])
    
    # Sort + de-dup
    df = df.sort_values('date').drop_duplicates(subset=['date'], keep='last')

    return df[['date', 'open', 'high', 'low', 'close', 'volume']]
