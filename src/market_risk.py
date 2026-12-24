"""
Market volatility risk assessment, 2022-2024
============================================
Author : Thuc Cao  |  https://github.com/DuyThucCao

Pipeline
--------
1. Load daily adjusted closes for nine ETFs and indices (saved copy, or Yahoo Finance)
2. Map FOMC rate changes and CPI / GDP release dates to trading days
3. Describe returns: moments, correlations, ADF / KPSS, normality tests
4. Fit ARIMA(1,1,0) and Student-t GARCH(1,1) per asset
5. Estimate daily 95% VaR for an equal-weight portfolio of four equity ETFs
6. Backtest VaR with the Kupiec test, in sample and one day ahead out of sample
7. Compare the size of portfolio moves on event days and on other days

Usage
-----
    python src/market_risk.py             # uses data/prices_2022_2024.csv
    python src/market_risk.py --refresh   # downloads prices again
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from arch import arch_model
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[1]
DATA, FIGURES, RESULTS = ROOT / "data", ROOT / "figures", ROOT / "results"

PORTFOLIO = ["SPY", "XLK", "XLF", "XLV"]           # investable, 25% each
BENCHMARKS = ["^GSPC", "^DJI", "^IXIC", "^RUA", "^VIX"]  # context only
START, END = "2022-01-01", "2024-12-31"
PORTFOLIO_VALUE = 1_000_000
ALPHA = 0.05
OOS_START = 250      # trading days used before the first out-of-sample forecast
REFIT_EVERY = 5      # refit GARCH parameters weekly, update volatility daily


# ── Data ─────────────────────────────────────────────────────────────────────

def load_prices(refresh=False):
    path = DATA / "prices_2022_2024.csv"
    if refresh or not path.exists():
        import yfinance as yf
        raw = yf.download(PORTFOLIO + BENCHMARKS, start=START, end=END,
                          auto_adjust=True, progress=False)
        if raw.empty:
            raise RuntimeError("Yahoo Finance returned no data.")
        raw["Close"][PORTFOLIO + BENCHMARKS].dropna().round(6).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def next_trading_days(dates, trading_index):
    """Map each date to the same or next available trading day."""
    index = pd.DatetimeIndex(trading_index)
    positions = index.searchsorted(pd.DatetimeIndex(dates))
    return index[positions[positions < len(index)]].unique()


def event_calendar(trading_index):
    fomc = pd.read_csv(DATA / "fomc_meetings_2022_2024.csv")
    fomc["date"] = pd.to_datetime(fomc["date"], format="%m/%d/%y")
    releases = pd.read_csv(DATA / "cpi_gdp_release_dates_2022_2024.csv", parse_dates=["date"])
    groups = {
        "FOMC": fomc.loc[fomc["change_bps"] != 0, "date"],
        "CPI": releases.loc[releases["release"] == "CPI", "date"],
        "GDP": releases.loc[releases["release"] == "GDP", "date"],
    }
    flags = pd.DataFrame(
        {name: trading_index.isin(next_trading_days(dates, trading_index)) for name, dates in groups.items()},
        index=trading_index,
    )
    flags["Any"] = flags.any(axis=1)
    return flags


# ── Risk model ───────────────────────────────────────────────────────────────

def fit_garch(returns_pct):
    return arch_model(returns_pct, vol="GARCH", p=1, q=1, mean="Constant", dist="t").fit(disp="off")


def student_t_quantile(alpha, nu):
    """Quantile of the unit-variance Student-t used by `arch`.

    `arch` standardises the t distribution, so the raw scipy quantile has to be
    multiplied by sqrt((nu - 2) / nu). Using the raw quantile overstates VaR.
    """
    return stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)


def kupiec(breaches, n, alpha=ALPHA):
    """Kupiec proportion-of-failures test. H0: breach rate equals alpha."""
    def loglik(p):
        return stats.binom.logpmf(breaches, n, p)
    lr = 2 * (loglik(breaches / n) - loglik(alpha)) if 0 < breaches < n else 2 * (0 - loglik(alpha))
    return {"breaches": int(breaches), "days": int(n), "breach_rate": breaches / n,
            "lr": float(lr), "p_value": float(stats.chi2.sf(lr, 1))}


def out_of_sample_var(returns_pct):
    """One-day-ahead VaR. Day t uses returns up to t-1 only."""
    forecasts, params = {}, None
    for i in range(OOS_START, len(returns_pct)):
        history = returns_pct.iloc[:i]
        if params is None or (i - OOS_START) % REFIT_EVERY == 0:
            params = fit_garch(history).params
        shocks = history - params["mu"]
        variance = shocks.var()
        for shock in shocks.to_numpy():
            variance = params["omega"] + params["alpha[1]"] * shock**2 + params["beta[1]"] * variance
        forecasts[returns_pct.index[i]] = (
            params["mu"] + np.sqrt(variance) * student_t_quantile(ALPHA, params["nu"]))
    return pd.Series(forecasts, name="VaR")


# ── Description and figures ──────────────────────────────────────────────────

def describe(returns):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # KPSS p-values are capped at table limits
        return pd.DataFrame({
            "min": returns.min(), "max": returns.max(), "std": returns.std(),
            "skew": returns.apply(stats.skew), "excess_kurtosis": returns.apply(stats.kurtosis),
            "adf_p": returns.apply(lambda x: adfuller(x)[1]),
            "kpss_p": returns.apply(lambda x: kpss(x, regression="c", nlags="auto")[1]),
            "shapiro_p": returns.apply(lambda x: stats.shapiro(x).pvalue),
            "jarque_bera_p": returns.apply(lambda x: stats.jarque_bera(x).pvalue),
        })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=150)
    plt.close(fig)


def make_figures(returns, portfolio, var_in, var_out, flags):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(returns.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation of daily log returns, 2022-2024")
    save(fig, "correlation_matrix")

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(portfolio, color="steelblue", alpha=0.6, lw=0.8, label="Portfolio return")
    ax.plot(var_in, color="grey", ls="--", lw=1, label="95% VaR, in sample")
    ax.plot(var_out, color="firebrick", lw=1.4, label="95% VaR, one day ahead, out of sample")
    tested = portfolio.loc[var_out.index]
    hits = tested[tested < var_out]
    ax.scatter(hits.index, hits, color="black", s=16, zorder=5, label=f"Out-of-sample breach ({len(hits)})")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Daily log return (%)")
    ax.set_title("Equal-weight portfolio of SPY, XLK, XLF, XLV against Student-t GARCH VaR")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=8, frameon=False)
    save(fig, "portfolio_var")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = portfolio.to_numpy()
    grid = np.linspace(x.min(), x.max(), 300)
    axes[0].hist(x, bins=50, density=True, color="steelblue", alpha=0.7)
    axes[0].plot(grid, stats.norm.pdf(grid, x.mean(), x.std()), "r--", label="Normal")
    axes[0].set_title("Portfolio returns"); axes[0].set_xlabel("%"); axes[0].legend()
    stats.probplot(x, dist="norm", plot=axes[1]); axes[1].set_title("Q-Q plot against Normal")
    save(fig, "portfolio_normality")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--refresh", action="store_true", help="download prices again")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

    prices = load_prices(args.refresh)
    returns = np.log(prices).diff().dropna() * 100          # daily log returns, %
    flags = event_calendar(prices.index).loc[returns.index]
    portfolio = returns[PORTFOLIO].mean(axis=1).rename("portfolio")

    table = describe(returns)
    table.round(4).to_csv(RESULTS / "return_diagnostics.csv")
    models = []
    for name in returns:
        garch = fit_garch(returns[name]).params
        arima = ARIMA(100 * np.log(prices[name]).to_numpy(), order=(1, 1, 0)).fit()
        models.append({"asset": name, "arima_ar1": arima.params[0], "alpha": garch["alpha[1]"],
                       "beta": garch["beta[1]"], "nu": garch["nu"]})
    pd.DataFrame(models).round(4).to_csv(RESULTS / "model_parameters.csv", index=False)

    fit = fit_garch(portfolio)
    var_in = fit.params["mu"] + fit.conditional_volatility * student_t_quantile(ALPHA, fit.params["nu"])
    var_out = out_of_sample_var(portfolio)
    tested = portfolio.loc[var_out.index]

    moves = portfolio.abs()
    events = {}
    for name in ["FOMC", "CPI", "GDP", "Any"]:
        on, off = moves[flags[name]], moves[~flags["Any"]]
        events[name] = {"days": int(flags[name].sum()), "mean_abs_return_pct": float(on.mean()),
                        "other_days_mean_abs_return_pct": float(off.mean()),
                        "welch_p": float(stats.ttest_ind(on, off, equal_var=False).pvalue)}

    var_usd = -var_in / 100 * PORTFOLIO_VALUE
    summary = {
        "sample": {"first_day": str(prices.index[0].date()), "last_day": str(prices.index[-1].date()),
                   "return_days": len(returns), "assets": len(returns.columns), "portfolio": PORTFOLIO},
        "garch_portfolio": {k: float(v) for k, v in fit.params.items()},
        "var_95_usd_on_1m": {"median": float(var_usd.median()), "min": float(var_usd.min()), "max": float(var_usd.max())},
        "kupiec_in_sample": kupiec((portfolio < var_in).sum(), len(portfolio)),
        "kupiec_out_of_sample": kupiec((tested < var_out).sum(), len(tested)),
        "event_days": events,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    make_figures(returns, portfolio, var_in, var_out, flags)

    print(table.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
