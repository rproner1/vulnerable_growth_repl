import numpy as np
import pandas as pd

from src.data.data_utils import average_growth, weekly_to_quarterly


def test_week_spanning_two_quarters_goes_to_the_later_one():

    # Example from footnote 4: the week ending Friday 2015-10-02 belongs to 2015Q4
    x = pd.Series(
        [1.0, 3.0, 10.0, 20.0],
        index=pd.to_datetime(['2015-09-18', '2015-09-25', '2015-10-02', '2015-10-09'])
    )
    expected = pd.Series(
        [2.0, 15.0],
        index=pd.date_range('2015-07-01', periods=2, freq='QS')
    )

    pd.testing.assert_series_equal(weekly_to_quarterly(x), expected)


def test_average_growth_excludes_current_quarter():

    x = pd.Series(
        [100.0, 1.0, 2.0, 3.0, 6.0, 8.0],
        index=pd.date_range('2000-01-01', periods=6, freq='QS')
    )

    # First value averages the four quarters after 2000Q1; the last four are not realized
    np.testing.assert_allclose(
        average_growth(x, 4),
        [3.0, 4.75, np.nan, np.nan, np.nan, np.nan]
    )
    np.testing.assert_allclose(
        average_growth(x, 1),
        [1.0, 2.0, 3.0, 6.0, 8.0, np.nan]
    )
