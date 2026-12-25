# Market Volatility Risk Assessment, 2022-2024

How much could a simple equity portfolio lose on a bad day, does the risk model hold up on data it
has not seen, and do markets really move more when the Fed changes rates?

This project estimates a daily 95% Value-at-Risk (VaR) for a simulated $1 million portfolio split
equally across SPY, XLK, XLF and XLV, using a Student-t GARCH(1,1) model, and tests it out of sample
with the Kupiec proportion-of-failures test.

## Results

| Question | Answer |
|---|---|
| Is the out-of-sample breach frequency consistent with 5%? | 27 breaches in 501 days (5.4% against an expected 5%). Kupiec p = 0.69, so the null of 5% unconditional breach frequency is not rejected; this is not a complete validation of the risk model |
| And in sample? | 49 breaches in 751 days (6.5%). Kupiec p = 0.067, which is borderline |
| How large is the daily 95% VaR on $1 million? | Median about $13,900, ranging from about $7,300 in calm markets to $31,000 in November 2022 |
| Do markets move more on Fed days? | Yes in this sample. The average absolute move was 1.47% on the 14 days with a rate change and 0.76% on days with no event (Welch p = 0.013) |
| On CPI and GDP days? | CPI: 1.08% (36 days, p = 0.12). GDP: 0.77% (36 days, p = 0.92). Neither differs significantly |

Every number comes from [`results/summary.json`](results/summary.json).

![Portfolio returns against VaR](figures/portfolio_var.png)

## Method

1. **Data.** Daily adjusted closes for four ETFs (SPY, XLK, XLF, XLV) and five indices (S&P 500,
   Dow Jones, Nasdaq Composite, Russell 3000, VIX), giving 751 daily log returns. The indices are
   context only. They are not in the portfolio.
2. **Event calendar.** The 14 FOMC rate changes (out of 24 meetings), 36 CPI releases and 36 GDP
   releases are mapped to the same or next trading day. CPI and GDP dates are ALFRED vintage dates.
3. **Diagnostics.** ADF rejects a unit root for all nine return series. Shapiro-Wilk and Jarque-Bera
   reject normality for all nine, which is why the model uses a Student-t distribution.
4. **Volatility.** GARCH(1,1) with a constant mean and Student-t errors. ARIMA(1,1,0) is fitted per
   asset as a check on the mean: the AR(1) terms are close to zero, so it is not used in the VaR.
5. **VaR.** `mu + sigma_t * q`, where `q` is the 5% quantile of the *unit-variance* Student-t.
6. **Backtest.** Each out-of-sample forecast for day *t* uses returns up to day *t-1* only.
   Parameters are refitted every five trading days, after a first window of 250 days.

![Portfolio normality](figures/portfolio_normality.png)
![Correlation matrix](figures/correlation_matrix.png)

## Correction, December 2026

A review of the first version found three problems, all fixed here:

- **VaR was too wide.** The `arch` package uses a Student-t scaled to unit variance, but the code used
  the raw t quantile. With about 12 degrees of freedom that overstates VaR by roughly 10%.
- **The portfolio was wrong in the script.** It averaged all nine series, including the VIX. It now
  holds only the four ETFs, as described.
- **CPI and GDP dates were not mapped.** The old file held annual values, not release dates. The two
  missing FOMC meetings of June and September 2024 were also added.

The poster and slides in `docs/` are the original course versions and were made before these fixes.

## Limitations

- The Kupiec test checks how many breaches occur, not whether they cluster.
- VaR says nothing about the size of losses beyond the threshold. Expected Shortfall is the next step.
- There are only 14 Fed days, they fall mostly in the volatile year 2022, and nothing here separates
  the effect of the announcement from the state of the market. It is an association, not a cause.
- The sample covers one rate cycle.

## Run it

```bash
git clone https://github.com/DuyThucCao/market-volatility-risk-assessment.git
cd market-volatility-risk-assessment
pip install -r requirements.txt

python src/market_risk.py                 # full analysis, a few seconds
python -m unittest discover -s tests -v   # five tests
streamlit run src/portfolio_app.py        # interactive dashboard
```

## Repository

```text
src/market_risk.py      analysis pipeline
src/portfolio_app.py    Streamlit dashboard
tests/                  quantile, calendar, Kupiec and look-ahead checks
data/                   prices, FOMC meetings, CPI and GDP release dates
results/                summary, diagnostics and model parameters
figures/                charts
docs/                   FOMC statements, original poster and slides
```

## License

MIT for the code. Prices come from Yahoo Finance and remain subject to its terms.
