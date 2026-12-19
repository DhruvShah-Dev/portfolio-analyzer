# Portfolio Analyzer

**Analyze a US stock portfolio, test strategies without fooling yourself, and see what hedge funds and insiders are doing. Free data, no API keys.**

[![Deploy on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=DhruvShah-Dev/portfolio-analyzer&branch=main&mainModule=Home.py)

## What you can do

| Page | Answers |
|---|---|
| **Home** | How did my portfolio do vs SPY? How risky is it? What mix would an optimizer suggest (with an out-of-sample check)? |
| **Strategy Lab** | Which weighting method, rebalance rhythm and weight cap hold up? Would copying a hedge fund's 13F have worked, given the real filing lag? |
| **Smart Money** | What are big funds holding and changing? Are officers and directors buying the same stocks? |
| **Factors and Risk** | What is the portfolio really betting on (value, size, momentum...)? How bad can it get (VaR, Monte Carlo, 2008/2020/2022 replays)? |
| **Portfolio Report** | The results in plain English (Claude if configured, built-in summary otherwise). |

Enter tickers and weights, or upload a broker CSV (`Ticker` plus `Weight`, `Shares` or `Value`).

## Run it

```bash
pip install -r requirements.txt
python -m streamlit run Home.py
```

Hedge-fund and insider data come from SEC EDGAR, which requires a contact in each request. Everything else works without it.

```bash
export SEC_USER_AGENT="Your Name your-email@example.com"        # bash
$env:SEC_USER_AGENT = "Your Name your-email@example.com"        # PowerShell
```

Optional: set `ANTHROPIC_API_KEY` (or run `ant auth login`) for the Claude-written report.

## Deploy your own public copy

1. Fork this repo, then click the **Deploy on Streamlit** badge above (set the repository to your fork).
2. Main file: `Home.py`. Python 3.11 or newer.
3. In **Settings > Secrets**, add `SEC_USER_AGENT = "Your Name your-email@example.com"` to enable fund and insider pages.
4. Do not add an Anthropic key to a public app: visitors would spend your credits.

Yahoo Finance sometimes rate-limits shared cloud servers; if prices fail to load, retry later.

## Data

| Data | Source |
|---|---|
| Prices | Yahoo Finance via `yfinance` |
| S&P 100 / 500 members | Wikipedia |
| Hedge fund holdings (13F), insider trades (Form 4) | SEC EDGAR |
| Style factors | Ken French data library |

## Honest limits

- Index lists are today's members, so backtests carry **survivorship bias**.
- 13F filings show long US stocks only and arrive up to 45 days late. Names are matched to tickers by text.
- Backtests are walk-forward and include trading costs, but a few years of data cannot prove skill.
- Educational tool, not investment advice.

## Develop

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

`backtest.py` holds the walk-forward engine every strategy runs through; pages in `pages/` only draw screens.

MIT licensed.
