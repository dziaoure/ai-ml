from __future__ import annotations
import numpy as np
import pandas as pd


def _rolling_vwap_proxy(tp: pd.Series, vol: pd.Series, window: int) -> pd.Series:
    '''
    VWAP proxy using daily bars
        typical_price = (H+L+C)/3
        vwap_proxy = sum(tp * vol) / sum(vol) over folling window
    '''
    num = (tp * vol).rolling(window, min_periods=window).sum()
    dem = vol.rolling(window, min_periods=window).sum()

    return num / dem


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    '''
    Input columns: date, ticker, open, high, low. close. volume
    Output: adds feature columns, keeps original columns
    '''
    df = panel.copy()
    df = df.sort_values(['ticker', 'date'])

    # Typical price for VWAP proxy
    df['tp'] = (df['high'] + df['low'] + df['close']) / 3.0

    out = []

    for ticker, g in df.groupby('ticker', sort=False):
        g = g.copy()

        # Returns
        g['ret_1d'] = g['close'].pct_change(1)
        g['ret_3d'] = g['close'].pct_change(3)
        g['ret_5d'] = g['close'].pct_change(5)

        # Volatillity (rolling std of returns)
        g['vol_5d'] = g['ret_1d'].rolling(5, min_periods=5).std()
        g['vol_10d'] = g['ret_1d'].rolling(10, min_periods=10).std()
        g['vol_20d'] = g['ret_1d'].rolling(20, min_periods=20).std()

        # Volume z-score
        vol_mean = g['volume'].rolling(20, min_periods=20).mean()
        vol_stsd = g['volume'].rolling(20, min_periods=20).std()
        g['vol_z20'] = (g['volume'] - vol_mean) / vol_stsd

        # Gap (open vs prior close)
        g['gap'] = (g['open'] - g['close'].shift(1)) / g['close'].shift(1)

        # VWAP-proxy windows
        for w in (5, 10, 20):
            g[f'vwap_{w}'] = _rolling_vwap_proxy(g['tp'], g['volume'], window=w)
            g[f'dist_vwap_{w}'] = (g['close'] - g[f'vwap_{w}']) / g[f'vwap_{w}']
            g[f'vwap_slope_{w}'] = g[f'vwap_{w}'].pct_change(3) # 3-day slope proxy

            # Above/below streak count (consecutive closes above VWAP)
            above = (g['close'] > g[f'vwap_{w}']).astype(int)

            # Compute consecutive runs
            streak = []
            run = 0

            for a in above.fillna(0).to_numpy():
                if a == 1:
                    run += 1
                else:
                    run = 0

                streak.append(run)

            g[f'above_vwap_streak_{w}'] = streak

            # Reclaim flag: was below yesterday, is above today
            g[f'vwap_reclaim_{w}'] = ((g['close'].shift(1) <= g[f'vwap_{w}'].shift(1)) & (g['close'] > g[f'vwap_{w}'])).astype(int)

        # Clean infinities
        g = g.replace([np.inf, -np.inf], np.nan)

        out.append(g)

    feat = pd.concat(out, ignore_index=True)

    # Drop helpser tp (optional; keep if you want)
    feat = feat.drop(columns=['tp'])

    return feat
        