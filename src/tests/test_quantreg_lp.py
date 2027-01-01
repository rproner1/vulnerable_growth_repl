import numpy as np
import pytest
from sklearn.linear_model import QuantileRegressor
from statsmodels.regression.quantile_regression import QuantReg

from src.train.train_utils import QuantRegLP


@pytest.fixture
def data():
    """
    Linear model whose error variance rises with the first predictor, so that
    the true slopes differ across quantiles.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = 1.0 + X @ np.array([0.5, -2.0]) + np.exp(0.5 * X[:, 0]) * rng.normal(size=200)

    return X, y


@pytest.mark.parametrize('fit_intercept', [True, False])
@pytest.mark.parametrize('quantile', [0.05, 0.25, 0.5, 0.75, 0.95])
def test_matches_sklearn_and_statsmodels(data, quantile, fit_intercept):

    X, y = data

    model = QuantRegLP(quantile=quantile, fit_intercept=fit_intercept).fit(X, y)
    params = np.append(model.intercept_, model.coef_)

    # sklearn solves the same linear program. alpha=0 turns off its L1 penalty
    sk = QuantileRegressor(quantile=quantile, alpha=0, fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(params, np.append(sk.intercept_, sk.coef_), atol=1e-6)

    # statsmodels needs an explicit constant, and is iterative so only approximate
    if fit_intercept:
        X_sm = np.column_stack([np.ones(len(X)), X])
        sm_params = QuantReg(y, X_sm).fit(q=quantile, max_iter=5000).params
    else:
        sm_params = np.append(0.0, QuantReg(y, X).fit(q=quantile, max_iter=5000).params)
    np.testing.assert_allclose(params, sm_params, atol=1e-3)
