# Vulnerable Growth Replication

Replication of Adrian, Boyarchenko and Giannone (2019), "Vulnerable Growth", *American Economic Review* 109(4), [doi:10.1257/aer.20161923](https://doi.org/10.1257/aer.20161923).

The paper models the distribution of future real GDP growth, conditional on current GDP growth and financial conditions (NFCI), in two steps:

1. quantile regressions of average GDP growth over the next 1 or 4 quarters, and
2. a skewed t-distribution matched to the predicted quantiles of each quarter.

## 1) Setup

This project uses Python 3.12. From the repo root:

```bash
uv sync
source .venv/bin/activate
```

### Downloading the data
Save both files under `data/raw`, keeping the FRED names:
- [Real GDP growth](https://fred.stlouisfed.org/graph/fredgraph.csv?id=A191RL1Q225SBEA) as `data/raw/A191RL1Q225SBEA.csv`
- [NFCI](https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI) as `data/raw/NFCI.csv`

Both series are revised over time, so results will not match the paper exactly.

## 2) The workflow

### Step A: prepare the data

```bash
python -m src.data.process_fred
```

- `--start-date`, `--end-date` — first and last quarter of the sample; default: the paper's, 1973Q1 to 2015Q4.
- `--horizons 1 4` — forecast horizons in quarters.
- `--plot` — plots the predictors and targets.

Creates `data/processed/features.csv`, `gdp_1.csv` and `gdp_4.csv`. Row `t` of a target is average growth from `t+1` to `t+h`.

### Step B: fit the conditional distributions

```bash
python -m src.train.train_quantreg --predictor-set gdpnfci --horizon 4
python -m src.train.train_quantreg --predictor-set gdpnfci --horizon 4 --oos
```

- `--predictor-set` — `gdpnfci`, `gdp`, or `const` (the unconditional distribution).
- `--horizon` — `1` or `4`.
- `--quantiles` — default: `0.05 0.25 0.5 0.75 0.95`.
- `--oos` — expanding window instead of the full sample.
- `--first-origin` — first out-of-sample forecast origin; default: `1992-10-01`.

Saves `quantiles.csv` and `skewed_t_params.csv` under `predictions/<in_sample|oos>/<predictor_set>/<horizon>/`.

### Step C: evaluate

Not written yet. The measures belong in `src/eval/eval_utils.py`.

## 3) Status

- [x] Data (Figure 2)
- [x] Expanding-window splits
- [x] Quantile regression: `fit_quantreg` in `src/train/train_utils.py` (Figures 3, 5, 6)
- [x] Skewed t: `src/train/skewed_t.py` (Figures 1, 7, 8)
- [x] Entropy, shortfall and longrise: `src/eval/eval_utils.py` (Figures 9, 13, 14)
- [ ] Predictive scores and PITs: `src/eval/eval_utils.py` (Figures 10, 11)
- [ ] VAR(4) bootstrap bounds (Figure 4)
- [ ] ML and nonparametric alternatives (Figure 12)

## Tests

```bash
python -m pytest src/tests
```

# Known issues
- Quantile crossings in 
┌────────────┬─────────┬────────────────────────┬──────────────┐
│ Predictors │ Horizon │        Quarters        │ What crosses │
├────────────┼─────────┼────────────────────────┼──────────────┤
│ gdpnfci    │ 1       │ 1978Q2                 │ Q5 > Q25     │
├────────────┼─────────┼────────────────────────┼──────────────┤
│ gdpnfci    │ 4       │ 1976Q1, 1977Q2, 1978Q2 │ Q5 > Q25     │
├────────────┼─────────┼────────────────────────┼──────────────┤
│ gdp        │ 4       │ 1978Q2                 │ Q75 > Q95    │
└────────────┴─────────┴────────────────────────┴──────────────┘

