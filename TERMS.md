# Terms of Use

Version 2026-12. Plain language, written by the author, not a lawyer. Read with [DISCLAIMER.md](DISCLAIMER.md). The code is licensed under the [MIT License](LICENSE); these terms explain what its output is and is not.

## What this is
A local analytics tool for US-listed stocks and ETFs. It reads your holdings and shows profit and loss, risk, forecasts and statistical signals (BUY / HOLD / SELL, stop and target levels, strategy backtests). It does not place orders, connect to a broker or hold money.

## Not investment advice
- The author is not registered with the SEC, FINRA or any state as an investment adviser, broker-dealer or analyst.
- Signals come from statistical models applied to past prices. They are not recommendations and do not consider your situation.
- You decide whether to trade, and you place every order yourself. For advice, use a registered adviser (check them at [adviserinfo.sec.gov](https://adviserinfo.sec.gov)).

## Risk you accept
- You can lose some or all of your money. Forecast ranges can be wrong.
- Backtests are simulations. Companies that left the S&P 500 are missing from the data, which makes past results look better than they were.
- Models change when retrained, so a signal today may differ tomorrow.

## If you share the output
Selling or regularly publishing buy and sell signals can require registration as an investment adviser under federal or state law. Never present backtests as real results or guaranteed returns. Get legal advice first.

## Your data
- Your portfolio is saved in `data/portfolio.csv` on this computer. The app has no accounts, server or analytics.
- Tickers (not share counts or values) are sent to Yahoo Finance to get prices. Fund and insider pages contact SEC EDGAR.
- The optional Claude report sends tickers, weights and summary statistics to Anthropic, only if you set it up and press the button.
- "Replace portfolio" in the sidebar deletes the saved file.

## Costs and tax
Trading costs and tax rates in the app are approximations as of December 2026 (10 basis points each way in backtests; 15% long-term and 24% short-term federal tax). They ignore state tax, the 3.8% net investment income tax and wash sales. This is not tax advice.

## No warranty
Provided "as is", as stated in the MIT License.
