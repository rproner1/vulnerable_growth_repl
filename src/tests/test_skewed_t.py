import numpy as np
import pytest
from scipy.stats import t

from src.train.skewed_t import skewed_t_cdf, skewed_t_pdf, skewed_t_ppf


@pytest.mark.parametrize('nu', [1, 2, 5, 30])
def test_skewed_t_alpha_zero_special_case(nu):

    n = 100
    y = np.random.randn(n)
    quantiles = np.linspace(0.1,0.9,9)
    
    st_pdf = skewed_t_pdf(y, mu=0.0, sigma=1.0, alpha=0.0, nu=nu)
    t_pdf = t.pdf(y, df=nu)

    st_cdf = skewed_t_cdf(y, mu = 0.0, sigma=1.0, alpha=0.0, nu=nu)
    t_cdf = t.cdf(y, df=nu)

    st_ppf = skewed_t_ppf(quantiles, mu=0.0, sigma=1.0, alpha=0.0, nu=nu)
    t_ppf = t.ppf(q=quantiles, df=nu)

    # Set absolute tolerance so test does not flag values as different that are both approx 0 
    np.testing.assert_allclose(st_pdf, t_pdf, atol=1e-8) 
    np.testing.assert_allclose(st_cdf, t_cdf, atol=1e-8)
    np.testing.assert_allclose(st_ppf, t_ppf, atol=1e-8)

