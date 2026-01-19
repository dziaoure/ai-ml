from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score
from sklearn.isotonic import IsotonicRegression

from src.utils import PROJECT_ROOT, ensure_dir
from src.metrics import precision_at_k, short_precision_at_k


DATASET_PATH = PROJECT_ROOT / 'data' / 'features' / 'dataset.parquet'
MODELS_DIR = PROJECT_ROOT / 'models'

# Explicit feature list so training/scoring always match
FEATURE_COLS = [
    'ret_1d', 'ret_3d', 'ret_5d',
    'vol_5d', 'vol_10d', 'vol_20d',
    'vol_z20', 'gap',
    'dist_vwap_5', 'dist_vwap_10', 'dist_vwap_20',
    'vwap_slope_5', 'vwap_slope_10', 'vwap_slope_20',
    'above_vwap_streak_5', 'above_vwap_streak_10', 'above_vwap_streak_20',
    'vwap_reclaim_5', 'vwap_reclaim_10', 'vwap_reclaim_20'
]

@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.10) -> Split:
    '''
    DSplit by time (global date order) to avoid leakage
    '''
    df = df.sort_values('date').reset_index(drop=True)
    n = len(df)

    if n < 300:
        print(f'WARNING dataset has only {n} rows. Model may be unstable. Consider adding more history/tickers')

    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))

    train = df.iloc[:i_train].copy()
    val = df.iloc[i_train:i_val].copy()
    test = df.iloc[i_val:].copy()

    return Split(train=train, val=val, test=test)


def make_xy(df: pd.DataFrame):
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df['y_up_2d'].astype(int).to_numpy()

    return X, y


def evaluate(name: str, y_true: np.ndarray, proba: np.ndarray):
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else float('nan')
    acc = accuracy_score(y_true, pred)
    prec = precision_score(y_true, pred, zero_division=0)
    print(f'{name:>5s} | AUC={auc:.4f} ACC={acc:.4f} PREC={prec:.4f}')


def rank_report(tag: str, y_true: np.ndarray, proba: np.ndarray):
    for k in (3, 5, 10):
        if len(y_true) >= k:
            p_at_k = precision_at_k(y_true, proba, k)
            s_at_k = short_precision_at_k(y_true, proba, k)
            print(f'{tag:>5s} | P@{k}={p_at_k:.3f} SHort@{k}={s_at_k:.3f}')


def bucket_report(y_true: np.ndarray, proba: np.ndarray):
    conf = np.abs(proba - 0.5) * 2
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    print('\nConfidence buckets (CAL):')

    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        n = int(m.sum())

        if n == 0:
            continue

        acc = float(((proba[m] >= 0.5).astype(int) == y_true[m]).mean())
        pos_rate = float(y_true[m].mean())
        print(f' conf({lo:.1f}, {hi:.1f}) n={n:4d} acc={acc:.3f} pos_rate={pos_rate:.3f}')


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f'Missing dataset: {DATASET_PATH}. Run: python -m src.make_dataset')
    
    ensure_dir(MODELS_DIR)

    df = pd.read_parquet(DATASET_PATH)

    # Drop any remaining NaNs in selected features (safety)
    df = df.dropna(subset=FEATURE_COLS + ['y_up_2d', 'date', 'ticker']).copy()

    # Basic class balance info
    y = df['y_up_2d'].astype(int)
    pos_rate = float(y.mean())
    print(f'Dataset rows={len(df):,} tickers={df["ticker"].nunique()} pos_rate={pos_rate:.3f}')

    split = time_split(df)

    X_train, y_train = make_xy(split.train)
    X_val, y_val = make_xy(split.val)
    X_test, y_test = make_xy(split.test)

    # Base classifier (strong baseline)
    clf = LogisticRegression(
        max_iter=2000,
        class_weight='balanced',
        n_jobs=None,
        solver='lbfgs'
    )
    clf.fit(X_train, y_train)

    # Raw probabilities
    p_train = clf.predict_proba(X_train)[:, 1]
    p_val = clf.predict_proba(X_val)[:, 1]
    p_test = clf.predict_proba(X_test)[:, 1]

    print('\nRaw metrics:')
    evaluate('train', y_train, p_train)
    evaluate('val', y_val, p_val)
    evaluate('test', y_test, p_test)

    # Probability calibration on validation (Isotonic)
    # Fit calirator on (p_val -> y_val)
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(p_val, y_val)

    p_train_c = calibrator.transform(p_train)
    p_val_c = calibrator.transform(p_val)
    p_test_c = calibrator.transform(p_test)

    print('\nCalibrated metrics:')
    evaluate('train', y_train, p_train_c)
    evaluate('val', y_val, p_val_c)
    evaluate('test', y_test, p_test_c)

    bucket_report(y_test, p_test_c)

    # Precision@K
    print('\nRanking metrics (RAW):')
    rank_report('Test', y_test, p_test)

    print('\nRanking metrics (CAL):')
    rank_report('Test', y_test, p_test_c)

    # Save artifacts
    dump(clf, MODELS_DIR / 'model.joblib')
    dump(calibrator, MODELS_DIR / 'calibrator.joblib')

    metadata = {
        'target': 'y_up_2d (close[t+2] > close[t])',
        'features': FEATURE_COLS,
        'rows': int(len(df)),
        'tickers': int(df['ticker'].nunique()),
        'date_min': str(df['date'].min().date()),
        'date_max': str(df['date'].max().date()),
        'pos_rate': pos_rate,
        'split': {'train_frac': 0.7, 'val_frac': 0.15}
    }
    (MODELS_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'\nSaved model artifacts to: {MODELS_DIR}')


if __name__ == '__main__':
    main()