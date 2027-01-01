"""
Makes the quarterly predictors and GDP growth targets from raw FRED data

Parameters
----------
--start-date: first quarter in the sample
--end-date: last quarter in the sample. Later data is never used, so the last h
    rows of each target are missing
--horizons: (direct) forecast horizons in quarters
--plot: plot the predictors and each target

Output
------
data/processed/features.csv with columns gdp and nfci, and one target file per
horizon, e.g., data/processed/gdp_4.csv. All are indexed by quarter start.

Example usage:
python -m src.data.process_fred
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data.data_common import (
    END_DATE,
    FRED_SERIES,
    HORIZONS,
    PROCESSED_DATA,
    RAW_DATA,
    START_DATE,
)
from src.data.data_utils import average_growth, save_target, weekly_to_quarterly


def parse_args(argv=None):

    p = argparse.ArgumentParser()

    p.add_argument('--start-date', type=str, default=START_DATE)
    p.add_argument('--end-date', type=str, default=END_DATE)
    p.add_argument('--horizons', nargs='+', default=HORIZONS, type=int)
    p.add_argument('--plot', action='store_true')

    return p.parse_args(argv)


def main(argv=None):

    args = parse_args(argv)

    os.makedirs(PROCESSED_DATA, exist_ok=True)

    figure_dir = Path('figures/exploratory')
    os.makedirs(figure_dir, exist_ok=True)

    raw = {}
    for series_id, name in FRED_SERIES.items():
        raw[name] = pd.read_csv(
            RAW_DATA / f'{series_id}.csv',
            index_col='observation_date',
            parse_dates=['observation_date']
        )[series_id]

    df = pd.DataFrame({
        'gdp': raw['gdp'],
        'nfci': weekly_to_quarterly(raw['nfci'])
    })
    df.index.name = 'date'
    df = df.loc[args.start_date:args.end_date]

    if df.isna().any(axis=None):
        raise ValueError('There are missing quarters.')

    df.to_csv(PROCESSED_DATA / 'features.csv', date_format='%Y-%m-%d')

    if args.plot:
        df.plot(secondary_y='nfci')
        plt.savefig(figure_dir / 'raw_data.png')
        plt.show()

    # Make targets
    for h in args.horizons:
        y = average_growth(df['gdp'], h)
        save_target(PROCESSED_DATA, 'gdp', y, h)

if __name__ == '__main__':
    main()
