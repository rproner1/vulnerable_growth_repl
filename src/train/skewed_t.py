"""
Skewed t-distribution of Azzalini and Capitanio (2003), eq. 3 of the paper:

    f(y) = 2/sigma * t(z; nu) * T(alpha * z * sqrt((nu+1) / (nu+z^2)); nu+1)

where z = (y-mu)/sigma, and t and T are the Student t PDF and CDF.

With alpha = 0 this is the t-distribution, which makes a convenient test.
"""


import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import t

from src.train.train_common import MATCHED_QUANTILES


def skewed_t_pdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: int) -> np.ndarray:
    z = (y-mu)/sigma
    return 2/sigma * t.pdf(z,df=nu) * t.cdf(alpha * z * np.sqrt((nu+1) / (nu+z**2)), df=nu+1)

def skewed_t_cdf_scalar(y: float, mu: float, sigma: float, alpha: float, nu: int) -> float:
    z = (y-mu)/sigma
    
    value_l, _ = quad(skewed_t_pdf, -np.inf, 0.0, args=(0.0, 1.0, alpha, nu)) 
    value_u, _ = quad(skewed_t_pdf, 0.0, z, args=(0.0, 1.0, alpha, nu)) 

    return value_l + value_u

def skewed_t_cdf(y: np.ndarray, mu: float, sigma: float, alpha: float, nu: int) -> np.ndarray:
    return np.array([skewed_t_cdf_scalar(y_i, mu, sigma, alpha, nu) for y_i in np.atleast_1d(y)])

def skewed_t_ppf_scalar(q: float, mu: float, sigma: float, alpha: float, nu: int) -> float:
    # Find root bounds
    a = -1
    while skewed_t_cdf(a, mu, sigma, alpha, nu) - q >=0:
        a *= 2

    b=1 
    while skewed_t_cdf(b, mu, sigma, alpha, nu) - q <=0:
        b *= 2

    # Solve for roots for standardized skewed-t
    z = brentq(lambda z: skewed_t_cdf(z, mu=0.0, sigma=1.0, alpha=alpha, nu=nu)-q, a=a, b=b, disp=True)

    return sigma*z + mu

def skewed_t_ppf(quantiles: np.ndarray, mu: float, sigma: float, alpha: float, nu: int) -> np.ndarray:
    return np.array([skewed_t_ppf_scalar(q_i, mu, sigma, alpha, nu) for q_i in np.atleast_1d(quantiles)])

def fit_skewed_t(quantile_preds: pd.DataFrame, quantiles=MATCHED_QUANTILES) -> pd.DataFrame:
    """
    Step 2: match the skewed t to the predicted quantiles of each quarter (eq. 4).

    Minimizes the squared distance over MATCHED_QUANTILES only, subject to
    sigma > 0 and nu a positive integer.

    Returns
    -------
    Parameters indexed like quantile_preds, with columns mu, sigma, alpha, nu
    """

    # Create a grid of (alpha, nu) values
    delta = np.linspace(-0.9992, 0.9992, 201)
    alphas = delta / np.sqrt(1 - delta**2)
    nus = np.arange(1,31)

    # Our left-hand side is a (n_quantiles, T) matrix of predicted quantiles
    Y = quantile_preds[[f'Q{q}' for q in quantiles]].T

    alphas_nus = [(alpha, nu) for alpha in alphas for nu in nus]
    losses = []
    mus = []
    sigmas = []
    for alpha, nu in alphas_nus:

        G_inv_ij = skewed_t_ppf(quantiles=quantiles, mu=0.0, sigma=1.0, alpha=alpha, nu=nu)
        X_ij = np.column_stack((np.ones_like(G_inv_ij), G_inv_ij))

        B_ij, _ = np.linalg.lstsq(X_ij, Y, rcond=None)
        mu_ij = B_ij[0]
        sigma_ij = B_ij[1]

        # Compute loss at each quarter and stack into a matrix
        squared_loss = ((Y - X_ij @ B_ij)**2).sum(axis=1)

        # Restrict to positive variance
        squared_loss = np.where(sigma_ij <= 0.0, np.inf, squared_loss)

        losses.append(squared_loss)
        mus.append(mu_ij)
        sigmas.append(sigma_ij)

    # Create (num combinations of alpha and nu, T) matrix of losses
    losses = np.concatenate(losses, axis=0)

    # Get index of min loss at each quarter. Array of indicies with shape (T,)
    best_idx = np.argmin(losses, axis=0) 
    cols_idx = np.arange(losses.shape[1])

    # Get params with min loss
    best_params = np.column_stack([
        mus[best_idx, cols_idx],
        sigmas[best_idx, cols_idx],
        alphas_nus[best_idx, cols_idx][0],
        alphas_nus[best_idx, cols_idx][1]
    ])

    return pd.DataFrame(best_params, columns=['mu', 'sigma', 'alpha'])





    


    raise NotImplementedError('TODO: step 2, skewed t matching')
