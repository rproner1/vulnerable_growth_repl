import logging

import numpy as np

SEED = 1

# Quantiles matched by the skewed t (eq. 4). The median is not one of them.
MATCHED_QUANTILES = [0.05, 0.25, 0.75, 0.95]

# name -> predictor columns (a constant is always included), keyed by --predictor-set.
PREDICTOR_SETS = {
    'gdpnfci': ['gdp', 'nfci'],
    'gdp': ['gdp'],
    'const': [], # Unconditional distribution (footnote 9)
}

def setup_runtime():
    """One call at the top of every main(): logging and seed."""
    logging.basicConfig(level=logging.INFO)
    np.random.seed(SEED)
