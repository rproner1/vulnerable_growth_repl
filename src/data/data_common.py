from pathlib import Path


DATA_ROOT = Path('data/')
PROCESSED_DATA = DATA_ROOT / 'processed'
RAW_DATA = DATA_ROOT / 'raw'

# FRED series id -> column name
FRED_SERIES = {
    'A191RL1Q225SBEA': 'gdp', # Real GDP growth, annualized quarterly rate
    'NFCI': 'nfci',           # National Financial Conditions Index, weekly
}

# Sample used in the paper
START_DATE = '1973-01-01'
END_DATE = '2015-10-01'

HORIZONS = [1, 4]
