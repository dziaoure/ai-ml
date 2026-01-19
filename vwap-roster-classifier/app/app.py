from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st


#------------- Paths --------------
ROOT = Path(__file__).resolve().parents[1]
ROSTER_PATH = ROOT / 'data' / 'processed' / 'roster.csv'
ROSTER_HISTORY_DIR = ROOT / 'data' / 'processed' / 'roster_history'

# ------------ Helpers ---------------
def load_roster(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    
    df = pd.read_csv(path)

    # Basic cleanup/typing
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    for c in ['p_up', 'confidence']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Derive directiob + p_down
    if 'p_up' in df.columns:
        df['p_down'] = 1.0 - df['p_up']
        df['signal'] = df['p_up'].apply(lambda x: 'LONG' if x >= 0.5 else 'SHORT')
        df['signal_strength'] = (df['p_up'] - 0.5).abs() * 2

    return df


def run_scoring() -> tuple[bool, str]:
    '''
    RUns: python -m src.score
    Returns (ok, output_text)
    '''
    try:
        # Ensure cwd is repo root so that module imports work
        p = subprocess.run(
            ['python', '-m', 'src.score'],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False
        )
        out = (p.stdout or '') + ('\n' + p.stderr if p.stderr else '')
        return (p.returncode == 0), out.strip()
    
    except Exception as e:
        return False, f'Failed to run scoring: {e}'


def format_pct(x: str) -> str:
    if pd.isna(x):
        return ''
    
    return f'{x}:.3f'


#-------------- UI ----------------
st.set_page_config(
    page_title='VWAP Roster Classifier',
    layout='wide'
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def load_css():
    css_path = Path(__file__).resolve().parent / "styles.css"

    with open(css_path) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html = True)

load_css()

col1, col2, col3 = st.columns([2, 1, 2])
with col2:
    image_path = Path(__file__).resolve().parent.parent / 'images/bar-chart.png'
    st.image(image_path, width=150)

st.title('VWAP Roster Classifier')

subtitle_html = """
        <p style="text-align: center;color:#fff; opacity:0.65; margin: 0 40px;">
        Decisiob-support ranking for VWAP execution - LONG/SHORT candidates with calibrated confidence.
        </p>
    """
st.markdown(subtitle_html, unsafe_allow_html=True)

st.write('')
st.write('')
st.markdown(
    '''
    **How to Use:**
    - Focus on **Top 3** most of the time
    - Raise **Min COnfidence** when you want fewer, cleaner names
    - Shorts typically need stronger VWAP confirmation
    '''
)
st.write('')

#--------- Controls -----------
colA, colB, colC = st.columns([2.0, 2.0, 1.0], vertical_alignment='bottom')

with colA:
    top_k = st.slider('Top K', min_value=1, max_value=25, value=10, step=1)

with colB:
    conf_min = st.slider('Min Confidence', min_value=0.0, max_value=1.0, value=0.30, step=0.1)

with colC:
    refresh = st.button('Run scoring now', type='primary', width='stretch')

#------- Run scoring on demand
if refresh:
    ok, out = run_scoring()

    if ok:
        st.success('Scoring completed. Reloaded `roster.csv`')
    else:
        st.error('Scoring failed.')
    
    with st.expander('Scoring output (stdout/stderr)'):
        st.code(out or '(no output)', language='text')

# ---- Load roster
df = load_roster(ROSTER_PATH)

if df.empty:
    st.warning(
        'No roster found yet. RUn scoring from terminal:\n\n' \
        'python -m src.score\n\n'
        'Then come back and refresh'
    )
    st.stop()
    
# ----- Header Stats
asof = df['date'].max()
tickers = df['ticker'].nunique() if 'ticker' in df.columns else len(df)
col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

col1.metric('As of', asof.strftime('%Y-%m-%d') if pd.notna(asof) else '-')
col2.metric('Tickers', str(tickers))
col3.metric('Avg p_up', f'{df["p_up"].mean():.3f}' if 'p_up' in df.columns else '-')
col4.metric('High-conf count', str(int((df['confidence'] >= conf_min).sum())) if 'confidence' in df.columns else '-')


# -- Filer by confidence threshold (using the confidence field)
df_work = df.copy()

if 'confidence' in df_work.columns:
    # Keep either strong LONGs or strong SHORTs based ob distabce from 0.5
    df_work = df_work[df_work['confidence'] >= conf_min].copy()


# -- Sort logic
df_long = df_work[df_work['signal'] == 'LONG'].sort_values('p_up', ascending=False)
df_short = df_work[df_work['signal'] == 'SHORT'].sort_values('p_up', ascending=True)
df_all = df_work.sort_values('p_up', ascending=False)

# ----- Columns to show (only if they exist) ---------
preferred_columns = [
    'ticker', 'date', 'close', 'p_up',
    'p_down', 'confidence', 'rank',
    'dist_vwap_20', 'vwap_reclaim_20', 'vol_z20', 'ret_3d'
]
show_cols = [c for c in preferred_columns if c in df.columns]

# TAbs
st.write('')
tab_long, tab_short, tab_all, tab_history = st.tabs(['LONG', 'SHORT', 'ALL', 'HISTORY'])

with tab_long:
    st.subheader('Top LONG Candidates')
    
    if df_long.empty:
        st.info('No LONG candidates meet the current confidence threshold')
    else:
        st.dataframe(
            df_long[show_cols].head(top_k),
            width='stretch',
            hide_index=True
        )

with tab_short:
    st.subheader('Top SHORT Candidates')

    if df_short.empty:
        st.info('No SHORT candiates meet the current confidence threshold')
    else :
        st.dataframe(
            df_short[show_cols].head(max(top_k, 15)),
            width='stretch',
            hide_index=True
        )

with tab_all:
    st.subheader('All Candidates (filtered by confidence)')
    st.dataframe(
        df_all[show_cols].head(max(top_k, 15)),
        width='stretch',
        hide_index=True
    )

    # Simple distriburion view
    st.markdown('### Probability Distribution')

    if 'p_up' in df_all.columns:
        st.bar_chart(df_all['p_up'].dropna().reset_index(drop=True))

with tab_history:
    st.subheader('Roster History')
    st.caption('Shows saved roster snapshots from `data/processed/roster_history`')

    if not ROSTER_HISTORY_DIR.exists():
        st.info('No `roster_history` directory found. Optional: enable history saving in `src/score.py`')
    else :
        files = sorted(ROSTER_HISTORY_DIR.glob('roster_*.csv'), reverse=True)

        if not files:
            st.info('No history files fund yet')
        else:
            labels = [f.name.replace('roster_', '').replace('.csv', '') for f in files]
            pick = st.selectbox('Select a date snapshot', options=labels, index=0)
            path = ROSTER_HISTORY_DIR / f'roster_{pick}.csv'
            hist = load_roster(path)

            if hist.empty:
                st.warning('SElecte hisotry file could not be loaded.')
            else:
                st.dataframe(
                    hist[[c for c in show_cols if c in hist.columns]].sort_values('p_up', ascending=False),
                    width='stretch',
                    hide_index=True
                )

st.divider()
st.caption('TipL: Keep confidence high when you want a tiny roster(Top 1-3). Lower it when you want a broader watchlist.')