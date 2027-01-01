import logging

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.base import BaseEstimator, RegressorMixin

from src.data.data_common import PROCESSED_DATA
from src.train.train_common import PREDICTOR_SETS

logger = logging.getLogger(__name__)

def load_data(predictor_set: str, horizon: int):
    """Predictors (without a constant) and target, both dated t."""
    X = pd.read_csv(PROCESSED_DATA / 'features.csv', index_col='date', parse_dates=['date'])
    y = pd.read_csv(PROCESSED_DATA / f'gdp_{horizon}.csv', index_col='date', parse_dates=['date'])['gdp']

    return X[PREDICTOR_SETS[predictor_set]], y

def make_expanding_splits(dates: pd.DatetimeIndex, horizon: int, first_origin: str):
    """
    Expanding-window splits, one per forecast origin from first_origin onwards.

    The target dated t is only realized at t+h, so the last h quarters up to and
    including the origin are purged from the training set.

    Returns
    -------
    List of (train_dates, origin)
    """
    expected = pd.date_range(dates.min(), dates.max(), freq='QS')
    if not dates.equals(expected):
        raise ValueError('There are missing quarters.')

    splits = []
    for i, origin in enumerate(dates):
        if origin < pd.Timestamp(first_origin):
            continue

        # Purge last horizon quarters from train set
        train_dates = dates[:max(i + 1 - horizon, 0)]
        if len(train_dates) == 0:
            raise ValueError('Training window is empty.')

        splits.append((train_dates, origin))

    return splits

class QuantRegLP(RegressorMixin, BaseEstimator):
    # RegressorMixin identifies the model as a regressor providing it with a score() method which evaluates the model on R2 by default
    # BaseEstimator supplies parameter introspection and configuration including get_params() and set_params(), cloning support, and the estimator's text representation

    """
    Solves quantile regression with LP
        min {c'z: y = Az, z >= 0}
    where 
    - c = [0', q1', (1-q)1']'
    - A = [X, -X, I, -I]
    - z = [param_pos, param_neg, u, v]
    - u = max(0, y - y_pred) and v = max(0, -(y-y_pred)).

    """

    def __init__(self, quantile, fit_intercept=True):
        self.quantile = quantile
        self.fit_intercept = fit_intercept

    def fit(self, X, y):

        X_train = np.array(X)
        n_rows = X_train.shape[0]

        if self.fit_intercept:
            X_train = np.column_stack([np.ones(n_rows),X_train])

        n_params = X_train.shape[1]

        c = np.concatenate([
            np.zeros(2*n_params), 
            np.full(n_rows, fill_value=self.quantile), 
            np.full(n_rows, fill_value=1-self.quantile)
        ])

        eye = np.eye(N=n_rows, M=n_rows)
        A = np.concatenate(
            [X_train,-X_train,eye,-eye],
            axis=1
        )

        result = linprog(c=c, A_eq=A, b_eq=y)
        solution = result.x

        if not result.success:
            failure = {
                1: "Iteration limit reached.",
                2: "Problem appears to be infeasible.",
                3: "Problem appears to be unbounded.",
                4: "Numerical difficulties encountered.",
            }
            raise RuntimeError(
                "Linear programming for QuantRegLP did not succeed.\n"
                f"Status is {result.status}: "
                + failure.setdefault(result.status, "unknown reason")
                + "\n"
                + "Result message of linprog:\n"
                + result.message
            )

        # Solution is an array of (params_pos, params_neg, u, v)
        params = solution[:n_params] - solution[n_params:2*n_params]

        self.n_iter_ = result.nit

        if self.fit_intercept:
            self.coef_ = params[1:]
            self.intercept_ = params[0]
        else:
            self.coef_ = params
            self.intercept_ = 0.0

        return self

    def predict(self, X):
        return self.intercept_ + X @ self.coef_

def fit_quantreg(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        quantiles: list[float]
    ) -> pd.DataFrame:
    """
    Step 1: linear quantile regressions (eqs. 1-2), one per quantile.

    Must add the constant itself, and work when X_train has no columns.

    Returns
    -------
    Predicted quantiles indexed like X_test, with columns Q5, Q25, ...
    """

    preds = {}
    for q in quantiles:
        model = QuantRegLP(quantile=q, fit_intercept=True).fit(X_train, y_train)
        preds[f'Q{round(q*100)}'] = model.predict(X_test)

    return pd.DataFrame(preds, index=X_test.index)
