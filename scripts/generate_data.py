"""Generate reproducible fictional weekly catering demand (no company data)."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate():
    rng = np.random.default_rng(42)
    dates = pd.date_range('2023-01-02', periods=156, freq='W-MON')
    t = np.arange(len(dates))
    demand = 260 + 1.2*t + 65*np.sin(2*np.pi*t/52) + 24*np.cos(4*np.pi*t/52) + rng.normal(0, 19, len(t))
    guests = np.maximum(0, np.rint(demand)).astype(int)
    frame = pd.DataFrame({'week_start': dates.strftime('%Y-%m-%d'), 'guests': guests})
    out = Path(__file__).resolve().parents[1] / 'data' / 'weekly_demand.csv'
    frame.to_csv(out, index=False)
    print(f'Generated {len(frame)} synthetic rows: {out}')


if __name__ == '__main__':
    generate()
