# Nasdaq 50 + AI Screener

A page summarizing Nasdaq's 50 largest companies by market cap and 40 AI companies,
with Sharpe ratio, OOS Sharpe, permutation p-value, implied volatility (IV),
profitability, cash flow, debt and YTD return, plus a short summary for each stock.

**Live page:** https://kyzelwgen.github.io/nasdaq-screener/

## How it updates

`.github/workflows/update.yml` runs every weekday at 20:30 UTC:

1. `screener/update.py` fetches the current top-50 list from Nasdaq, and 5 years of daily
   prices, option chains and annual financials from Yahoo Finance (yfinance).
2. It computes the metrics and writes `docs/index.html` and `docs/data.json`.
3. It commits the result and deploys it to GitHub Pages.

To run it by hand: **Actions → Update screener → Run workflow**.

If a stock's data can't be fetched, the previous run's values are used (`docs/data.json`).

## Files

- `screener/update.py`: data fetching, metrics, page generation
- `screener/universe.py`: names, sectors and the AI universe (40 companies)
- `screener/template.html`: page template

## Method (short)

- **Sharpe:** 5 years of daily adjusted returns, risk-free rate ^IRX, ×√252
- **OOS Sharpe:** first 70% in-sample, last 30% out-of-sample
- **Permutation p:** sign-flip test, 5,000 repetitions, one-sided
- **IV:** expiry closest to 42 days (25–60), average call + put IV at the 2 strikes nearest the price
- **Financials:** last completed fiscal year (Yahoo Finance)

Not investment advice.

## Run locally

```bash
pip install -r requirements.txt
python screener/update.py            # fetch data and write docs/
python screener/update.py --offline  # rebuild the page from docs/data.json only
```
