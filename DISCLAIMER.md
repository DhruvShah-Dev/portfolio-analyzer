# Disclaimer

Portfolio Analyzer is a free, open-source educational and research tool. By using it you accept the points below. This is a plain-language notice, not legal advice.

## Not investment advice

- Nothing in this software, its output, its documentation or any post about it is investment, financial, tax, legal or accounting advice, or an offer or solicitation to buy or sell any security.
- The author is not a registered investment adviser, broker-dealer, analyst or fiduciary, and has no relationship with you.
- Do not make investment decisions based on this tool alone. Talk to a licensed professional about your situation.
- You are solely responsible for your own decisions and for following the laws and regulations that apply to you.

## Hypothetical results and risk

- Every performance figure is **hypothetical**, computed after the fact with a model. No real money was traded. Simulated results have inherent limits: they are built with hindsight, ignore taxes, slippage, liquidity and market impact, and cannot capture how you would have behaved in real time.
- **Past performance does not predict future results.** A strategy that worked in a backtest can lose money, including all of it, in real markets.
- Optimizers, factor models, Value at Risk, Monte Carlo and stress tests are estimates based on historical data. Real losses can be larger than any figure shown.
- A few years of data cannot prove skill. Strong results may be luck or a flaw in the test.

## Known limits of the data and methods

- **Signals and forecasts:** BUY / HOLD / SELL, stops, targets and ranges are statistical outputs on past prices. They are often wrong; the Scorecard and Track Record pages show how often.
- **Survivorship bias:** model and strategy backtests buy a stock only after it joined the S&P 500, but companies that later left the index are missing. The Strategy Lab page uses today's members for its whole history. Both flatter results.
- **13F filings** show only long US-listed equity positions of large managers, are reported quarterly and arrive up to 45 days after quarter end. A fund may have already sold what you see. Matching fund holdings to tickers is done by text and can be wrong.
- **Form 4 data** (insider trades) is parsed automatically and may be incomplete or misclassified. Insider buying is not a guarantee of anything.
- Funds and companies named in the app are shown only because they file public reports. Copying a fund is not recommended by this tool.
- Data may be wrong, delayed, adjusted or missing. Check anything important against the original source.

## AI-written text

The optional report can use a Claude model to write a summary. AI text can contain mistakes or misleading wording. It is a reading aid, not advice. If you enable it, tickers, weights and summary statistics of the loaded portfolio are sent to Anthropic's API under your own credentials. It is off by default and the built-in summary sends nothing.

## No warranty, limited liability

The software is provided "as is", without warranty of any kind, as stated in the [MIT License](LICENSE). To the fullest extent permitted by law, the author and contributors are not liable for any loss or damage, including financial loss, arising from the use of or inability to use the software or its output.

## Third-party data and terms

The project does not own this data. You are responsible for using it within each provider's terms.

| Data | Source | Note |
|---|---|---|
| Prices, company figures | Yahoo Finance via the `yfinance` library | `yfinance` is not affiliated with or endorsed by Yahoo. Yahoo's data is intended for personal use. Check Yahoo's terms before any other use. |
| List of US-listed companies and funds | Nasdaq Trader symbol files | Public files. |
| Fund holdings (13F), insider trades (Form 4) | SEC EDGAR | Public filings. The SEC requires every user to identify themselves in `SEC_USER_AGENT` and to follow its [fair access policy](https://www.sec.gov/os/webmaster-faq#developers). Use your own contact details, never someone else's. |
| Style factors | Kenneth R. French Data Library | Free for research use. Cite the source if you publish results. |
| S&P 100 / 500 member lists | Wikipedia | Text is available under CC BY-SA 4.0. |

## Names and trademarks

S&P 500 and S&P 100 are trademarks of S&P Global. All other names (funds, companies, data providers, Claude, Anthropic, Streamlit, Yahoo) belong to their owners. This project is independent and is not affiliated with, sponsored by or endorsed by any of them.

## Privacy

The app runs on your computer. The project has no server, no accounts and no analytics, and does not collect your data. Your portfolio is saved in `data/portfolio.csv`; prices, models and filings are stored in `data` and `.cache`. Requests go to the data providers listed above, and the SEC sees the contact line you set. Only if you turn on the Claude report does portfolio data go to Anthropic, as described above.
