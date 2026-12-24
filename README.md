# Portfolio Toolkit

**Analyze a US stock portfolio, test strategies without fooling yourself, and see what hedge funds and insiders are doing. Free data, no API keys.**

## Three parts, one toolkit

| Part | What it is | Where |
|---|---|---|
| **Portfolio Analyzer** (app) | Streamlit app: value, risk, forecasts and signals for your portfolio, tested strategies, funds and insiders. | This page |
| **Research report** | Investment-committee style review: did an equal-industry U.S. allocation beat the broad market after costs, risk and factors? | [research/](research/README.md) |
| **Trading research** | Streamlit lab for single-stock rules (buy-and-hold, moving averages, RSI) and a five-session direction model, with honest out-of-sample checks. | [trading-research/](trading-research/README.md) |

They share one habit: report results that survive costs, lags and out-of-sample tests, and say so when they do not. The three parts use separate data and requirements files, so run each from its own folder.

## What you can do

| Page | Answers |
|---|---|
| **Portfolio** | What is it worth, what did I gain, and what does the model say about each holding? |
| **Risk** | How much could I lose? Which stocks carry the risk? What if 2020 or 2022 happened again? |
| **Forecast** | What range should I expect over the next 1 to 3 months? |
| **Optimize** | What mix would be steadier, and which trades get me there after costs and tax? |
| **Screener** | How do all S&P 500 stocks rank today, with entry, stop and size? |
| **Scorecard** | How good are the models really, year by year, against simple rules? |
| **Track Record** | What did we predict, and what happened? |
| **Strategy** | Do famous intraday and long-term strategies survive costs and new data? |
| **Strategy Lab** | Which weighting method and rebalance rhythm hold up? Would copying a hedge fund's 13F have worked, given the real filing lag? |
| **Smart Money** | What are big funds holding and changing? Are officers and directors buying the same stocks? |
| **Factors** | What is the portfolio really betting on (value, size, momentum...)? |
| **Report** | The results in plain English (Claude if configured, built-in summary otherwise). |

Upload a broker CSV with shares and cost, or just tickers and weights. Funds and stocks outside the S&P 500 work too, without a model signal.

## What the tests found

All numbers are out of sample and after costs.

| Test, 2022 to Dec 2026 | Return / year | Sharpe | Worst fall |
|---|---|---|---|
| SPY | +10.7% | 0.38 | -25% |
| All liquid S&P 500 stocks, equal weight | +10.6% | 0.41 | -20% |
| Our model's top 25, monthly | +15.0% | 0.38 | -32% |
| Momentum 12-1 | +18.8% | 0.38 | -51% |
| Our buy/sell timing system | -3.6% | -0.66 | -21% |

- **No strategy clearly beat SPY for the risk taken.** The higher returns came with deeper falls.
- **The buy/sell timing system lost money.** The app says so next to its signals.
- **Volatility forecasts are the useful part.** They beat "same as last month" in six of seven years.
- **Intraday:** one of six strategies made money after costs, on only 270 trades. That can easily be luck.

## Run it on your computer

Needs Python 3.11 or newer. Nothing is hosted: the app runs locally in your browser.

```bash
git clone https://github.com/DhruvShah-Dev/portfolio-analyzer.git
cd portfolio-analyzer
pip install -r requirements.txt
```

**Build the data and models once.** Run these in order:

```bash
python scripts/update_data.py        # S&P 500 list and prices since 2016
python scripts/build_panel.py        # features
python scripts/train.py              # LightGBM, about 20 minutes
python scripts/train_dl.py --wf --final   # deep models, over an hour on an RTX 2060
python scripts/compare_models.py     # blend weights
python scripts/backtest.py
python scripts/backtest_timing.py
python scripts/make_plan.py          # today's signals
python scripts/update_intraday.py    # hourly bars
python scripts/run_strategies.py     # Strategy page
```

No GPU? Skip `train_dl.py` and `compare_models.py`. The app then uses LightGBM alone.

**Start the app:**

```bash
python -m streamlit run Home.py
```

It opens at http://localhost:8501. Upload your CSV or load the sample.

**After each market close:** `python scripts/daily.py` updates prices, signals and the prediction log in about 2 minutes. Around 6:30 pm New York time works well. If Yahoo is missing a day, the script rebuilds it from hourly prices. To refresh the Strategy page, run `update_intraday.py` and `run_strategies.py`. Retrain about once a quarter by repeating the steps from `train.py` on.

**Optional: hedge-fund and insider pages.** These use SEC EDGAR, which requires a contact in each request. Set it in the same terminal before starting the app (the value is never saved to any file):

```bash
export SEC_USER_AGENT="Your Name your-email@example.com"        # bash / macOS / Linux
$env:SEC_USER_AGENT = "Your Name your-email@example.com"        # PowerShell
```

**Optional: Claude-written report.** Set `ANTHROPIC_API_KEY` (or run `ant auth login`). Without it, the report page uses a built-in summary.

## Screenshots

**Portfolio**, with the sample holdings.

![Portfolio page: value, profit, today's action for each holding, sectors and growth against SPY](docs/images/portfolio.png)

**Screener.** The line under the table says how following the signals did in the test.

![Screener page: BUY signals with stop, target and size, and a price chart](docs/images/screener.png)

The next four were taken before the dark design. The content is the same.

**Strategy Lab: copy a hedge fund's 13F portfolio.** Berkshire rarely trades, so copying on the filing date (what you could really do) and at quarter end (impossible) nearly overlap.

![Berkshire clone backtest: growth of $1 for the filing-date copy, quarter-end copy and SPY](docs/images/clone-berkshire.png)

**A fast trader is different.** For Renaissance Technologies the impossible quarter-end copy soars, while the realistic filing-date copy tracks SPY. The gap is the cost of the filing lag.

![Renaissance clone backtest with controls, growth chart and statistics table](docs/images/clone-renaissance.png)

**Coverage check.** Fund filings list company names, not tickers. Every quarter shows how much of the top holdings was matched.

![Data coverage per quarter: 97% to 100% of top holdings matched](docs/images/clone-coverage.png)

**Smart Money: funds and insiders.** Officers and directors are kept apart from 10% holders, so a large investor building a stake is not mistaken for insider buying.

![Insider scan table splitting officer/director trades from 10%-holder trades](docs/images/insider-scan.png)

## Data

| Data | Source |
|---|---|
| Prices | Yahoo Finance via `yfinance` |
| S&P 100 / 500 members and join dates | Wikipedia |
| Hedge fund holdings (13F), insider trades (Form 4) | SEC EDGAR |
| Style factors | Ken French data library |

Each source has its own terms; see [DISCLAIMER.md](DISCLAIMER.md). Not affiliated with any of them, or with any fund or company shown.

## Honest limits

- The models use each stock only from the day it joined the S&P 500. Companies that later left are still missing, so backtests keep some **survivorship bias**. Strategy Lab uses today's members throughout.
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
python -m pytest tests        # 96 tests, run scripts/update_data.py first
```

The research and trading-research folders have their own checks (`python research/validate.py` and `cd trading-research && python -m pytest`).

`src/upa/` holds the data, models and tests of strategies. The root `backtest.py` is the engine for Strategy Lab. Pages in `pages/` only draw screens. Security notes: [docs/SECURITY.md](docs/SECURITY.md).

MIT licensed, provided as is, without warranty.
