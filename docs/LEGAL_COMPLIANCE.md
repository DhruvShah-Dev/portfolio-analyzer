# Legal notes: United States

**Read this first.** These are research notes by the project author, not legal advice, written in December 2026. Rules change; items marked **(verify)** deserve a fresh look. Before sharing signals, charging for them or putting the app online, ask a lawyer.

The position depends on who uses the software and how.

| Use | Position in short |
|---|---|
| You, your own money, your own computer | Not acting as an adviser to anyone. Tax law and data-source terms still apply. |
| The code is public and others run it themselves | Each person runs their own copy on data they download. The author sends them no signals. But the code does produce buy and sell output, and a disclaimer alone does not settle how a regulator would see that. |
| You send signals to friends, a group or followers | Can count as investment advice or as publishing it. The terms forbid it. |
| You sell the tool or its output | May require registration as an investment adviser, plus consumer and data-licence rules. |
| It places orders, or runs as a service for others | Not built. Broker rules, privacy law and security duties would apply. |

## Securities law
- **Investment Advisers Act of 1940.** An adviser is someone who, for compensation, is in the business of advising others about securities. Smaller advisers usually register with their state rather than the SEC. State definitions differ **(verify)**.
- **Publisher's exclusion.** General, impersonal, regular publications can fall outside the definition (*Lowe v. SEC*, 1985). It does not cover advice tailored to a person, and it is not a safe assumption for a signal group.
- **Fraud rules** (Exchange Act Section 10(b), Rule 10b-5) apply to everyone, registered or not. Never present a backtest as a real result or a promise.
- **Marketing Rule** (Rule 206(4)-1) limits how registered advisers may show hypothetical performance.
- **Insider trading:** the app uses public data only. Form 4 and 13F filings are public. Do not add private information.

## Trading rules that affect the numbers
- US stocks settle one business day after the trade (T+1).
- Margin accounts have extra rules for frequent day trading (FINRA Rule 4210) **(verify, changes were proposed)**. The intraday tests ignore them.
- Short selling needs a share to borrow (Regulation SHO). The intraday tests include shorts for research only.

## Tax
- Gains on shares held a year or less are taxed as ordinary income; longer ones at 0, 15 or 20%, plus 3.8% net investment income tax for some, plus state tax **(verify each year)**.
- **Wash sales** (Internal Revenue Code Section 1091): a loss is disallowed if you buy the same or a substantially identical security within 30 days before or after. The app does not check for this. Take care when Optimize suggests selling at a loss.
- Rates and fees in `src/upa/config.py` are estimates.

## Data and names
- **Yahoo Finance** through `yfinance`: unofficial, personal use, no redistribution. This covers prices and company figures.
- **Nasdaq Trader** symbol lists, **SEC EDGAR** filings and the **Kenneth French** library are public files with their own terms. EDGAR asks every user to identify themselves in `SEC_USER_AGENT`.
- **Wikipedia** member lists: CC BY-SA 4.0.
- S&P 500 is a trademark of S&P Global, used here only as a description.
- Do not publish downloaded data or trained models.

## Privacy
Your holdings stay on your computer. The optional Claude report sends tickers, weights and summary numbers to Anthropic, only when you set it up and press the button. Loading other people's holdings, or hosting the app for them, can bring state and federal privacy rules into play.

## What the project does about it
| Duty | How | Where |
|---|---|---|
| Say it is not advice | Three confirmations on first launch, the sidebar of every page, above the Optimize result | `TERMS.md`, `DISCLAIMER.md`, `app/common.py` |
| No misleading results | Shows costs, missing companies and failures; the signal pages say that following the signals did worse than SPY | Screener, Portfolio, Optimize, Scorecard |
| No orders or passwords | None built | whole project |
| Local only | Server listens on 127.0.0.1, no usage statistics | `.streamlit/config.toml` |
| Keep a record | Every call is logged and followed | `scripts/track_screener.py` |
