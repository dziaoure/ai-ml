from __future__ import annotations
import pandas as pd


def add_label_tplus2(panel_with_geatures: pd.DataFrame) -> pd.DataFrame:
    '''
        Label:
        y = 1 if close(t + 2) > close(t) else 0
    '''
    df = panel_with_geatures.copy()
    df = df.sort_values(['ticker', 'date'])

    out = []

    for _, g in df.groupby('ticker', sort=False):
        g = g.copy()
        g['close_tplus2'] = g['close'].shift(-2)
        g['y_up_2d'] = (g['close_tplus2'] > g['close']).astype('float')  # float to allow NaN

        # Last two tows dont't have t+2
        g.loc[g['close_tplus2'].isna(), 'y_up_2d'] = pd.NA
        out.append(g)

    return pd.concat(out, ignore_index=True)
