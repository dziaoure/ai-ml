from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from joblib import load
from datetime import date

import json

from src.utils import PROJECT_ROOT, ensure_dir
from src.features import add_features

PROCESSED_PANEL = PROJECT_ROOT / 'data' / 'processed' / 'panel.parquet'
MODELS_DIR = PROJECT_ROOT / 'models'
OUT_DIR = PROJECT_ROOT / 'data' / 'processed'


def main(top_k: int = 10, min_conf: float = 0.55):
    if not PROCESSED_PANEL.exists():
        raise FileExistsError(f'Missing panel: {PROCESSED_PANEL}. Run: python -m src.build_panel')
    
    model_path = MODELS_DIR / 'model.joblib'
    cal_path = MODELS_DIR / 'calibrator.joblib'
    meta_path = MODELS_DIR / 'metadata.json'

    if not model_path.exists() or not cal_path.exists() or not meta_path.exists():
        raise FileExistsError('Missing model artifacts. Run: python -c src.train')
    
    clf = load(model_path)
    calibrator = load(cal_path)

    # Read metadata toget feature columns
    meta = json.loads(meta_path.read_text())
    feature_cols = meta['features']

    panel = pd.read_parquet(PROCESSED_PANEL)
    feat = add_features(panel)

    # For scoring: pick the latest feature-ready row per ticker
    # Require the heaviest windows to be present (vwap_20, etc.)
    required = ['vwap_20', 'vol_20d', 'vol_z20']
    feat_sc = feat.dropna(subset=required + feature_cols).copy()

    latest = (
        feat_sc.sort_values(['ticker', 'date'])
        .groupby('ticker', as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    if latest.empty:
        raise ValueError('No feature-ready rows found. Likely not enough history for rolling windows.')
    
    X = latest[feature_cols].to_numpy(dtype=float)
    p_raw = clf.predict_proba(X)[:, 1]
    p = calibrator.transform(p_raw)

    latest['p_up'] = p
    latest['confidence'] = np.abs(p - 0.5) * 2  # 0..1 distance from 0.5
    latest['rank'] = latest['p_up'].rank(ascending=False, method='first').astype('int')

    latest['signal'] = 'NEUTRAL'
    latest.loc[latest['p_up'] >= 0.6, 'signal'] = 'LONG'
    latest.loc[latest['p_up'] <= 0.4, 'signal'] = 'SHORT'

    roster = latest[['date', 'ticker', 'close', 'p_up', 'confidence', 'signal', 'rank', 
                     'dist_vwap_20', 'vwap_reclaim_20', 'vol_z20', 'ret_3d']].copy()
    
    roster = roster.sort_values('p_up', ascending=False)
    roster_filtered = roster[(roster['p_up'] >= min_conf) | (roster['p_up'] <= (1 - min_conf))]

    ensure_dir(OUT_DIR)
    out_path = OUT_DIR / 'roster.csv'
    roster.to_csv(out_path, index=False)

    print(f'Saved: {out_path}')
    print('\nTop roster (by p_up):')
    print(roster.head(top_k).to_string(index=False))

    print(f'\nFiltered roster (|p_up - 0.5| >= {min_conf - 0.5:.2f}: {len(roster_filtered)}/{len(roster)}')
    print(roster_filtered.head(top_k).to_string(index=False))

    # Save daily scoring history
    hist_dir = OUT_DIR / 'roster_history'
    ensure_dir(hist_dir)

    asof = roster["date"].max().strftime("%Y-%m-%d")
    roster.to_csv(hist_dir / f'roster_{asof}.csv', index=False)


if __name__ == '__main__':
    main()