# Portfolio Toolkit

**Analyze a US stock portfolio, test strategies without fooling yourself, and see what hedge funds and insiders are doing. Free data, no API keys.**

## Three parts, one toolkit

| Part | What it is | Where |
|---|---|---|
| **Portfolio Analyzer** (app) | Streamlit app: analyze a portfolio, backtest strategies with realistic filing lags, follow funds and insiders. | This page |
| **Research report** | Investment-committee style review: did an equal-industry U.S. allocation beat the broad market after costs, risk and factors? | [research/](research/README.md) |
| **Trading research** | Streamlit lab for single-stock rules (buy-and-hold, moving averages, RSI) and a five-session direction model, with honest out-of-sample checks. | [trading-research/](trading-research/README.md) |

They share one habit: report results that survive costs, lags and out-of-sample tests, and say so when they do not. The three parts use separate data and requirements files, so run each from its own folder.

## What you can do

| Page | Answers |
|---|---|
| **Home** | How did my portfolio do vs SPY? How risky is it? What mix would an optimizer suggest (with an out-of-sample check)? |
| **Strategy Lab** | Which weighting method, rebalance rhythm and weight cap hold up? Would copying a hedge fund's 13F have worked, given the real filing lag? |
| **Smart Money** | What are big funds holding and changing? Are officers and directors buying the same stocks? |
| **Factors and Risk** | What is the portfolio really betting on (value, size, momentum...)? How bad can it get (VaR, Monte Carlo, 2008/2020/2022 replays)? |
| **Portfolio Report** | The results in plain English (Claude if configured, built-in summary otherwise). |

Enter tickers and weights, or upload a broker CSV (`Ticker` plus `Weight`, `Shares` or `Value`).

## Screenshots

**Strategy Lab: copy a hedge fund's 13F portfolio.** Berkshire rarely trades, so copying on the filing date (what you could really do) and at quarter end (impossible) nearly overlap.

![Berkshire clone backtest: growth of $1 for the filing-date copy, quarter-end copy and SPY](docs/images/clone-berkshire.png)

**A fast trader is different.** For Renaissance Technologies the impossible quarter-end copy soars, while the realistic filing-date copy tracks SPY. The gap is the cost of the filing lag.

![Renaissance clone backtest with controls, growth chart and statistics table](docs/images/clone-renaissance.png)

**Coverage check.** Fund filings list company names, not tickers. Every quarter shows how much of the top holdings was matched.

![Data coverage per quarter: 97% to 100% of top holdings matched](docs/images/clone-coverage.png)

**Smart Money: funds and insiders.** Officers and directors are kept apart from 10% holders, so a large investor building a stake is not mistaken for insider buying.

![Insider scan table splitting officer/director trades from 10%-holder trades](docs/images/insider-scan.png)

## Run it on your computer

Needs Python 3.11 or newer. Nothing is hosted: the app runs locally in your browser.

```bash
git clone https://github.com/DhruvShah-Dev/portfolio-analyzer.git
cd portfolio-analyzer
pip install -r requirements.txt
python -m streamlit run Home.py
```

It opens at http://localhost:8501 with a sample portfolio, so you can click around right away.

**Optional: hedge-fund and insider pages.** These use SEC EDGAR, which requires a contact in each request. Set it in the same terminal before starting the app (the value is never saved to any file):

```bash
export SEC_USER_AGENT="Your Name your-email@example.com"        # bash / macOS / Linux
$env:SEC_USER_AGENT = "Your Name your-email@example.com"        # PowerShell
```

**Optional: Claude-written report.** Set `ANTHROPIC_API_KEY` (or run `ant auth login`). Without it, the report page uses a built-in summary.

## Data

| Data | Source |
|---|---|
| Prices | Yahoo Finance via `yfinance` |
| S&P 100 / 500 members | Wikipedia |
| Hedge fund holdings (13F), insider trades (Form 4) | SEC EDGAR |
| Style factors | Ken French data library |

Each source has its own terms; see [DISCLAIMER.md](DISCLAIMER.md). Not affiliated with any of them, or with any fund or company shown.

## Honest limits

- Index lists are today's members, so backtests carry **survivorship bias**.
- 13F filings show long US stocks only and arrive up to 45 days late. Names are matched to tickers by text.
- Backtests are walk-forward and include trading costs, but a few years of data cannot prove skill.

## Disclaimer

**Educational tool, not investment advice.** All results are hypothetical, and past performance does not predict future returns. Data can be wrong or late. The author is not an investment adviser and accepts no liability for losses. Read the full [DISCLAIMER.md](DISCLAIMER.md) before using it.

## Develop

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The research and trading-research folders have their own checks (`python research/validate.py` and `cd trading-research && python -m pytest`).

`backtest.py` holds the walk-forward engine every strategy runs through; pages in `pages/` only draw screens.

MIT licensed, provided as is, without warranty.
