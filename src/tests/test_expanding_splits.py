import pandas as pd
import pytest

from src.train.train_utils import make_expanding_splits

FIRST_ORIGIN = '1992-10-01'


@pytest.fixture
def dates():
    return pd.date_range('1973-01-01', '2015-10-01', freq='QS')


@pytest.mark.parametrize('horizon', [1, 4])
def test_last_training_target_is_realized_at_origin(dates, horizon):

    splits = make_expanding_splits(dates, horizon, FIRST_ORIGIN)

    assert splits[0][1] == pd.Timestamp(FIRST_ORIGIN)
    assert splits[-1][1] == dates[-1]

    for train_dates, origin in splits:
        assert train_dates[0] == dates[0]
        # Exactly the origin: no look-ahead, but no more purged than needed
        assert train_dates[-1] + pd.DateOffset(months=3 * horizon) == origin


def test_missing_quarter_raises(dates):

    with pytest.raises(ValueError, match='missing quarters'):
        make_expanding_splits(dates.delete(10), 1, FIRST_ORIGIN)


def test_empty_training_window_raises(dates):

    with pytest.raises(ValueError, match='Training window is empty'):
        make_expanding_splits(dates, 4, '1973-01-01')
