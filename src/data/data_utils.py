from pathlib import Path

import pandas as pd


def weekly_to_quarterly(x: pd.Series) -> pd.Series:
    """
    Averages a weekly series within each quarter, dated at quarter start.

    FRED dates each NFCI week by the Friday it ends on, so a week spanning two
    quarters is assigned to the later one, as in footnote 4 of the paper.
    """
    return x.resample('QS').mean()

def average_growth(x: pd.Series, h: int) -> pd.Series:
    """
    Average growth over the next h quarters, (x(t+1) + ... + x(t+h)) / h, dated t.

    x is already an annualized quarterly growth rate, so no rescaling is needed.
    """
    return x.rolling(h).mean().shift(-h)

def save_target(dir: Path, name: str, x: pd.Series, h: int):
    x.name = name
    x.to_csv(dir / f'{name}_{h}.csv', date_format='%Y-%m-%d')
