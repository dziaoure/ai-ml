from __future__ import annotations
from pathlib import Path
import pandas as pd

from src.utils import PROJECT_ROOT, ensure_dir
from src.features import add_features
from src.labels import add_label_tplus2

PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
FEATURES_DIR = PROJECT_ROOT / 'data' / 'features'


def main():
    ensure_dir(FEATURES_DIR)

    panel_path = PROCESSED_DIR / 'panel.parquet'

    if not panel_path.exists():
        raise FileNotFoundError(f'Missing {panel_path}. Run: python -m src.build_panel')
    
    panel = pd.read_parquet(panel_path)

    feat = add_features(panel)
    ds = add_label_tplus2(feat)

    # For training, drop rows with missing label and with missing required feature windows
    # (this implicitly drops the warmup period for rolling features.)
    train = ds.dropna(subset=['y_up_2d', 'ret_1d', 'vwap_20', 'vol_20d', 'vol_z20'])

    out_path = FEATURES_DIR / 'dataset.parquet'
    train.to_parquet(out_path, index=False)

    print(f'Saved: {out_path}')
    print(f'Rows: {len(train):,}')
    print(f'Tickers: {train["ticker"].nunique()}')
    print(f'Date range: {train["date"].min().date()} -> {train["date"].max().date()}')


if __name__ == '__main__':
    main()