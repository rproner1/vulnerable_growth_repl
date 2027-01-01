"""
Two-step conditional distribution of GDP growth: quantile regressions, then a
skewed t matched to the predicted quantiles of each quarter.

Predictions are dated by forecast origin t, not by the target quarter t+h.

Run from the repo root:

    python -m src.train.train_quantreg --predictor-set gdpnfci --horizon 4
    python -m src.train.train_quantreg --predictor-set gdpnfci --horizon 4 --oos
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.data_common import HORIZONS
from src.train.skewed_t import fit_skewed_t
from src.train.train_common import MATCHED_QUANTILES, PREDICTOR_SETS, setup_runtime
from src.train.train_utils import fit_quantreg, load_data, make_expanding_splits

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fit the two-step conditional distribution")
    p.add_argument('--predictor-set', type=str, required=True, choices=list(PREDICTOR_SETS))
    p.add_argument('--horizon', type=int, required=True, choices=HORIZONS)
    p.add_argument(
        '--quantiles',
        nargs='+',
        type=float,
        default=[0.05, 0.25, 0.5, 0.75, 0.95]
    )
    p.add_argument('--oos', action='store_true', help='Expanding window instead of full sample')
    p.add_argument(
        '--first-origin',
        type=str,
        default='1992-10-01',
        help='First forecast origin when --oos is set'
    )
    args = p.parse_args(argv)

    missing = set(MATCHED_QUANTILES) - set(args.quantiles)
    if missing:
        p.error(f'--quantiles must include {sorted(missing)} to fit the skewed t')

    return args


def main(argv=None):
    args = parse_args(argv)
    setup_runtime()

    X, y = load_data(args.predictor_set, args.horizon)

    if args.oos:
        logger.info('Fitting out-of-sample quantile regressions...')
        splits = make_expanding_splits(X.index, args.horizon, args.first_origin)
        preds = pd.concat([
            fit_quantreg(X.loc[train], y.loc[train], X.loc[[origin]], args.quantiles)
            for train, origin in splits
        ])
    else:
        logger.info('Fitting in-sample quantile regressions...')
        train = y.index[y.notna()]
        preds = fit_quantreg(X.loc[train], y.loc[train], X, args.quantiles)

    logger.info('Matching skewed t-distributions...')
    params = fit_skewed_t(preds)

    pred_dir = (
        Path('predictions')
        / ('oos' if args.oos else 'in_sample')
        / args.predictor_set
        / str(args.horizon)
    )
    pred_dir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(pred_dir / 'quantiles.csv')
    params.to_csv(pred_dir / 'skewed_t_params.csv')
    logger.info('Predictions saved to %s', pred_dir)


if __name__ == '__main__':
    main()
