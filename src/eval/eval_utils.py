"""
Vulnerability measures and density forecast evaluation for a single quarter.

params and uncond_params are (mu, sigma, alpha, nu) of the conditional density f
and the unconditional density g (--predictor-set const).
"""
import numpy as np
from scipy.integrate import quad
from src.train.skewed_t import skewed_t_pdf, skewed_t_ppf

def entropy(y, params, uncond_params) -> float:
    """Computes log(f/g)*f"""
    f = lambda y: skewed_t_pdf(y, *params)
    g = lambda y: skewed_t_pdf(y, *uncond_params)
    return np.log(f(y)/g(y))*f(y)

def downside_entropy(params, uncond_params) -> float:
    """Integral of (log f - log g) * f below the median of f (eq. 5)."""
    median = skewed_t_ppf(0.5, *params)
    ld, _ = quad(entropy, -np.inf, median, args=(params, uncond_params))
    return ld

def upside_entropy(params, uncond_params) -> float:
    """Integral of (log f - log g) * f above the median of f (eq. 6)."""
    median = skewed_t_ppf(0.5, *params)
    lu, _ = quad(entropy, median, np.inf, args=(params, uncond_params))
    return lu

def expected_shortfall(params, pi: float = 0.05) -> float:
    """Average of the conditional quantile function over [0, pi]."""
    sf, _ = quad(skewed_t_ppf, a=0.0, b=pi, args=params)
    return sf

def expected_longrise(params, pi: float = 0.05) -> float:
    """Average of the conditional quantile function over [1-pi, 1]."""
    lr, _ = quad(skewed_t_ppf, a=1-pi, b=1.0, args=params)
    return lr

def predictive_score(y_true: float, params) -> float:
    """Predictive density at the realized value."""
    raise NotImplementedError('TODO: predictive score')

def pit(y_true: float, params) -> float:
    """Predictive CDF at the realized value."""
    raise NotImplementedError('TODO: probability integral transform')
