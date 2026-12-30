# Portfolio Toolkit

**Analyze a US stock portfolio, test strategies without fooling yourself, and see what hedge funds and insiders are doing. Free data, no API keys.**

## Three parts, one toolkit

| Part | What it is | Where |
|---|---|---|
| **Portfolio Analyzer** (app) | Streamlit app: value, risk, forecasts and signals for your portfolio, tested strategies, funds and insiders. | This page |
| **Research report** | Investment-committee style review: did an equal-industry U.S. allocation beat the broad market after costs, risk and factors? | [research/](research/README.md) |
| **Trading research** | Streamlit lab for single-stock rules (buy-and-hold, moving averages, RSI) and a five-session direction model, with honest out-of-sample checks. | [trading-research/](trading-research/README.md) |

They share one habit: report results that survive costs, lags and out-of-sample tests, and say so when they do not. The three parts use separate data and requirements files, so run each from its own folder.

> [!WARNING]
> **Not investment advice. You can lose some or all of your money.** BUY, SELL, HOLD, targets and forecasts are formula results from past data. In our own test since 2022, following the buy and sell signals **lost 3.6% a year while SPY gained 10.8%**. By using the app you accept the [Terms of Use](TERMS.md) and [Disclaimer](DISCLAIMER.md).

![Portfolio page: money put in and value now, growth against SPY, and an action for each holding](docs/images/portfolio.png)

*Screenshots use the sample portfolio.*

## What you can do

Every input and chart has an (i) that explains it in simple words.

| Page | Answers |
|---|---|
| **Portfolio** | What did I put in, what is it worth, how would the same money have done in SPY, and what does the model say about each holding? |
| **Risk** | What does a bad day cost me? What if 2020, 2022 or April 2025 happened again? Am I too concentrated? |
| **Forecast** | Where could my money be in 1 week to 1 year? |
| **Optimize** | What should I sell, buy and keep to spread my money better? Can keep your winners. |
| **Factors** | What am I really betting on (size, value, profitability...)? How would I have done in 2008? |
| **Report** | The results in plain English (Claude if configured, built-in summary otherwise). |
| **Screener** | How does each S&P 500 stock rank today, why, and is the company healthy? Also covers 250 companies outside the index. |
| **Strategy** | Would $10,000 in famous strategies have beaten simply holding the market? |
| **Simulation** | What if I had traded with my own rules ("sell 25% at +5%")? Shows every trade and a replay. |
| **Scorecard** | What did $10,000 following our signals become? |
| **Track Record** | What happened after every call, live and in the test years? |
| **Smart Money** | What are big funds holding and changing? Are insiders buying the same stocks? |
| **Strategy Lab** | Which weighting method holds up? Would copying a fund's 13F have worked, given the filing lag? |

Upload an Excel or CSV file from your broker, type tickers and weights, or copy a fund's latest 13F. Funds and stocks outside the S&P 500 are counted too, usually without a signal.

## What the tests found

All numbers are out of sample and after costs.

| Test, 2022 to 28 Dec 2026 | Return / year | Sharpe | Worst fall |
|---|---|---|---|
| SPY | +10.8% | 0.38 | -24% |
| All liquid S&P 500 stocks, equal weight | +10.8% | 0.42 | -20% |
| Our model's top 25, monthly | +14.9% | 0.38 | -32% |
| Momentum 12-1 | +18.6% | 0.38 | -51% |
| Our buy/sell timing system | -3.6% | -0.66 | -21% |

- **No strategy clearly beat SPY for the risk taken.** The higher returns came with deeper falls.
- **The buy/sell timing system lost money.** The app says so next to its signals.
- **Following every BUY since 2025** made 0.2% per average buy after costs. The same money in SPY made 0.5%.
- **Volatility forecasts are the useful part.** They beat "same as last month" in six of seven years.
- **Intraday:** none of six strategies clearly beat trading costs.

## Run it on your computer

Needs Python 3.11 or newer. Nothing is hosted: the app runs locally in your browser.

```bash
git clone https://github.com/DhruvShah-Dev/portfolio-analyzer.git
cd portfolio-analyzer
pip install -r requirements.txt
```

**Get prices and start** (a few minutes):

```bash
python scripts/update_data.py
python -m streamlit run app/Home.py
```

It opens at http://localhost:8501. Portfolio, Risk, Optimize (with the stocks you own), Forecast for the whole portfolio and Simulation work now.

**Add signals and the other pages.** Run these once, in order:

```bash
python scripts/train.py                   # LightGBM, about 20 minutes
python scripts/backtest.py
python scripts/train_dl.py --wf --final   # deep models, over an hour on an RTX 2060
python scripts/compare_models.py          # blend weights
python scripts/backtest_timing.py
python scripts/make_plan.py               # today's signals, stops and targets
python scripts/update_intraday.py         # hourly bars
python scripts/run_strategies.py          # Strategy page
python scripts/update_health.py           # company health
python scripts/pick_stocks.py 250         # optional: companies outside the S&P 500, about 10 minutes
python scripts/update_history.py          # prices before 2016, for Simulation and the 2008 crisis on Risk
python scripts/predict_extra.py           # signals for the companies outside the index
```

No GPU? Skip `train_dl.py`, `compare_models.py`, `backtest_timing.py` and `make_plan.py`. The app then uses LightGBM alone, without stops and targets.

`pick_stocks.py` checks about 5,000 companies. Yahoo may then refuse company-health requests for a while; the next daily run tries again.

**After each market close:** `python scripts/daily.py` updates prices, signals, company health (weekly), the call log and the Strategy page. If Yahoo is missing a day, the script keeps the prices it already saved, or rebuilds the day from hourly prices. Retrain about once a quarter by repeating the steps from `train.py` on.

**Optional: hedge-fund and insider pages.** These use SEC EDGAR, which requires a contact in each request. Set it in the same terminal before starting the app (the value is never saved to any file):

```bash
export SEC_USER_AGENT="Your Name your-email@example.com"        # bash / macOS / Linux
$env:SEC_USER_AGENT = "Your Name your-email@example.com"        # PowerShell
```

**Optional: Claude-written report.** Set `ANTHROPIC_API_KEY` (or run `ant auth login`). Without it, the report page uses a built-in summary.

## Screenshots

**Optimize.** What to sell, buy and keep, with the reason.

![Optimize page: suggested sales and buys with price, amount and reason](docs/images/optimize.png)

**Screener.** The line under the table says how following the signals did in the test.

![Screener page: BUY signals with stop, target and size, and why a stock is ranked high](docs/images/screener.png)

**Simulation.** Any strategy or rule on past prices.

![Simulation page: $10,000 in a momentum strategy, with a replay of buys and sells](docs/images/simulation.png)

The next four were taken before the current design. The content is the same.

**Strategy Lab: copy a hedge fund's 13F portfolio.** Berkshire rarely trades, so copying on the filing date (what you could really do) and at quarter end (impossible) nearly overlap.

![Berkshire clone backtest: growth of $1 for the filing-date copy, quarter-end copy and SPY](docs/images/clone-berkshire.png)

**A fast trader is different.** For Renaissance Technologies the impossible quarter-end copy soars, while the realistic filing-date copy tracks SPY. The gap is the cost of the filing lag.

![Renaissance clone backtest with controls, growth chart and statistics table](docs/images/clone-renaissance.png)

**Coverage check.** Fund filings list company names, not tickers. Every quarter shows how much of the top holdings was matched.

![Data coverage per quarter: 97% to 100% of top holdings matched](docs/images/clone-coverage.png)

**Smart Money: funds and insiders.** Officers and directors are kept apart from 10% holders, so a large investor building a stake is not mistaken for insider buying.

![Insider scan table splitting officer/director trades from 10%-holder trades](docs/images/insider-scan.png)

## Automatic updates (Windows)

```
powershell -ExecutionPolicy Bypass -File scripts\schedule.ps1
```

This adds two tasks to Windows Task Scheduler. Add `-Remove` to take them away.

| Task | New York time | What it does |
|---|---|---|
| Portfolio US update | 6:30 pm, Monday to Friday | Waits until Yahoo has the day for 98% of stocks (4 more tries, half an hour apart), then runs `daily.py` |
| Portfolio US check | 8:00 am, Tuesday to Saturday | Runs it again only if prices were missing, incomplete or corrected, without waiting |

- The tasks wake the computer from sleep if Windows allows wake timers, but cannot turn it on. A missed run starts when the computer is back. You must be logged in; a locked screen is fine.
- A short or failed download never replaces the saved prices. After the last failed try you get a Windows notification. Details are in `data/auto.log`.
- Yahoo has no fixed publishing time. A [GitHub workflow](.github/workflows/yahoo-timing.yml) checks 40 stocks per market every half hour and writes down only when the day was there, never a price. The results, and a suggested time after 15 trading days, are on the [yahoo-timing branch](https://github.com/DhruvShah-Dev/portfolio-analyzer/tree/yahoo-timing).

## Data

| Data | Source |
|---|---|
| Prices, company figures | Yahoo Finance via `yfinance` |
| List of US-listed companies and funds | Nasdaq Trader |
| S&P 100 / 500 members and join dates | Wikipedia |
| Hedge fund holdings (13F), insider trades (Form 4) | SEC EDGAR |
| Style factors | Ken French data library |

Each source has its own terms; see [DISCLAIMER.md](DISCLAIMER.md). Not affiliated with any of them, or with any fund or company shown.

## Honest limits

- The models use each stock only from the day it joined the S&P 500. Companies that later left are still missing, so backtests keep some **survivorship bias**. Strategy Lab uses today's members throughout.
- Company health comes from Yahoo and never changes a signal: there is too little history to test it.
- The 250 companies outside the index are chosen for heavy trading and clean prices, not for their outlook. The models were not trained on them. `scripts/check_extra.py` tests the LightGBM part on them for 2020 to 2026: the ranking was better than chance in 6 of 7 years, against 5 of 7 for the S&P 500. Both edges are small, and choosing companies that are popular today flatters this test.
- Prices go back to a company's first day on Yahoo (1962 at the earliest), but only Simulation and Risk use the years before 2016. Models and backtests start in 2016. Old prices are of companies that survived, real trading then cost far more than the 0.10% assumed, and where Yahoo has no opening price the close of the day before is used.
- 13F filings show long US stocks only and arrive up to 45 days late. Names are matched to tickers by text.
- Tax estimates use flat rates (24% short term, 15% long term) and ignore state tax and wash sales.
- Yahoo sometimes publishes late or loses a day for a while. Every page shows the date of its prices.
- The timing result changes with the random seed: -4.4% to +0.7% a year over nine seeds.
- A few years of data cannot prove skill.

## Disclaimer

**Educational tool, not investment advice.** All results are hypothetical, and past performance does not predict future returns. Data can be wrong or late. The author is not an investment adviser and accepts no liability for losses. Read the full [DISCLAIMER.md](DISCLAIMER.md) before using it.

## Develop

```bash
pip install -r requirements-dev.txt
python -m pytest tests        # run scripts/update_data.py first
```

The research and trading-research folders have their own checks (`python research/validate.py` and `cd trading-research && python -m pytest`).

`src/upa/` holds the data, models and strategy tests; `src/upa/lab/` holds the engine for Strategy Lab, Smart Money, Factors and Report. `app/Home.py` lists the pages in `app/views/`, which only draw screens. The (i) texts are in `app/help_text.py`. Security notes: [docs/SECURITY.md](docs/SECURITY.md). Legal notes: [docs/LEGAL_COMPLIANCE.md](docs/LEGAL_COMPLIANCE.md).

MIT licensed, provided as is, without warranty.
