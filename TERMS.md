# Terms of Use

Version 2026-12-29. Read together with [DISCLAIMER.md](DISCLAIMER.md). By installing, running or using this software you accept both. **If you do not accept, do not use it.**

These terms were written by the project author, not a lawyer, and are not legal advice. [docs/LEGAL_COMPLIANCE.md](docs/LEGAL_COMPLIANCE.md) has the author's notes on the US rules behind them.

## In short
- It is a calculator for your own research. **It is not investment advice.**
- **You can lose some or all of your money.**
- The numbers can be wrong, late or missing. Check everything before you act.
- Every decision, order, tax return and loss is yours.
- Do not send its signals to other people or sell them.

## 1. What this software is
A free, open-source tool that runs on your own computer. It reads your holdings and computes profit and loss, risk, forecasts and statistical signals (BUY / HOLD / SELL, stops, targets, quantities, and back-tests). It does not place orders, connect to your broker, hold your money or know your personal circumstances.

## 2. Not investment advice
- The author is **not** registered with the SEC, FINRA, any state, or any other regulator in any country, as an investment adviser, broker-dealer, analyst or other intermediary.
- Nothing shown is advice, a recommendation, research, a solicitation or an offer to buy or sell any security. This includes words such as "buy", "sell", "hold", "add", "trim", "stop", "target" and "don't pay above", and any quantity or price. They are labels for the output of formulas that you run on your own computer.
- The output does not consider your income, goals, debts, tax position, experience or ability to bear loss. It is not a suitability assessment.
- Using the software does not make you a client of the author. The author owes you no advisory or fiduciary duty, is not paid for the output and does not see it.
- For advice, use a registered investment adviser (check them at [adviserinfo.sec.gov](https://adviserinfo.sec.gov)), or a licensed adviser in your country.

## 3. Financial risks you accept
- *Past performance does not predict future results.*
- **Loss:** you can lose some or all of your money. Do not invest money you cannot afford to lose, or borrowed money.
- **Models:** forecasts, signals and ranges are estimates from past data. They can be wrong for long periods, and can change from one day to the next.
- **Back-tests and simulations:** these are hypothetical. Nobody traded them. Companies that later left the S&P 500 are missing (survivorship bias), and they use free data and assumed costs. Real results will usually be worse. In the author's own test since 2022, following the BUY and SELL signals did worse than holding SPY.
- **Extreme events:** crashes, and trading halts can cause losses larger than any figure shown. "Bad day" and "bad case" figures are not the maximum loss.
- **Stops:** a stop level does not guarantee an exit at that price.
- **Concentration and liquidity:** a few stocks, or small companies, can fall sharply or be hard to sell.
- **Intraday and short selling:** the Strategy page covers these for research only. Most intraday strategies lose to trading costs.
- **Data and software errors:** prices are unofficial and delayed. Splits, spin-offs, dividends and symbols can be wrong. The software can contain bugs.

## 4. Who may use it, and how
- You must be at least 18 and able to enter a contract.
- It is meant for personal research and education, on your own computer, with your own money.
- You must follow the laws where you live. It is written for US-listed stocks and funds and is not offered in any place where using or distributing it would be unlawful.

## 5. What you must not do
- Publish, sell, post or forward its signals, forecasts or "picks" to other people, including in group chats, social media or paid communities. That can require registration as an investment adviser under federal or state law.
- Present results as guaranteed or risk-free, or advertise a track record taken from back-tests.
- Suggest that the author, Yahoo, the SEC or anyone else endorses you, your results or your product.
- Use it to manipulate prices, front-run, or trade on material non-public information.
- Offer it as a public or multi-user service without your own legal advice, registrations, data licences and security.
- Connect it to a broker for automated trading without following the rules that apply and your broker's terms.
- Remove or hide these terms or the disclaimers when you run or share the app.
- Use it to break any law.

## 6. How these terms and the MIT licence fit together
The source code is released under the [MIT licence](LICENSE), and nothing here takes away a right that licence gives you over the **code**. These terms cover **running the app and using its output**. They also describe duties that come from the law and from data providers, which apply whatever the code licence says. If you copy, change or sell the code, you are responsible for your version and for every approval it needs.

## 7. Your data
- Portfolio files, models and logs stay in the project's `data/` folder on your computer. The author never receives them, and the app has no analytics.
- The app downloads public market data from Yahoo Finance, Nasdaq Trader and Wikipedia. The Smart Money, Strategy Lab and "Copy a fund" features contact SEC EDGAR, and Factors contacts the Kenneth French data library. Those requests contain stock tickers or fund numbers, never your quantities or prices paid. EDGAR also sees the contact line you set. As with any website, those companies can see your internet address.
- The optional Claude report sends tickers, weights and summary statistics to Anthropic, only if you set up a key and press the button.
- Do not load another person's holdings without their permission.
- You are responsible for securing your computer, for removing account numbers and tax IDs from broker files, and for deleting files you no longer need. The sidebar's "Replace portfolio" button deletes the saved portfolio. See [docs/SECURITY.md](docs/SECURITY.md).

## 8. Third-party data, names and software
- Prices come from Yahoo Finance through the open-source `yfinance` library, the S&P 500 list from Wikipedia, and the list of US listings from Nasdaq Trader. You download them yourself, under those providers' terms, which generally limit use to personal use and forbid redistribution. You are responsible for following them. Access can stop at any time.
- S&P 500 is a trademark of S&P Global. SPY, VOO, Yahoo, Fidelity, Schwab, Robinhood, Claude and other names belong to their owners. Names are used only to describe data, indices and file formats. **This project is not affiliated with, sponsored by or endorsed by any of them.**
- Strategy names describe published ideas. The people and firms linked to them have not reviewed or endorsed this project.
- Open-source libraries are used under their own licences.

## 9. Tax and charges
Charges and tax figures are approximations based on rules as understood in December 2026, and they change. They are not tax or accounting advice. They ignore state tax, the 3.8% net investment income tax and wash sales. Check with a tax professional before you sell or file.

## 10. No warranty
To the maximum extent the law allows, the software, its output, the documents and the data it downloads are provided **"as is" and "as available"**, without warranties of any kind, whether express, implied or statutory. That includes accuracy, completeness, timeliness, merchantability, fitness for a purpose, non-infringement, and uninterrupted or error-free operation. The author has no duty to support, update or fix it.

## 11. Limit of liability
To the maximum extent the law allows, the author and contributors are **not liable** for any loss or damage arising from the software, its output, its data, or your inability to use it. This covers trading losses, missed gains, taxes, penalties, fees, lost data, security incidents, and any indirect, special or consequential loss. It applies whether the claim is in contract, tort (including negligence) or otherwise, even if the author knew the loss was possible. Because the software is free, if liability cannot be excluded, it is limited to the amount you paid the author for it, or the lowest amount the law allows.

## 12. If you cause a claim
To the extent the law allows, you agree to cover the author's reasonable losses and costs from a third party's claim that arises because you broke these terms or the law, shared its output, or offered your own version or service.

## 13. What these terms do not limit
Nothing here excludes liability or removes a consumer or other right that the law does not allow to be excluded or removed.

## 14. Changes and general
- These terms can change. The app asks you to accept again when the version changes. You can stop using the software at any time by deleting it. Sections 2, 3 and 8 to 14 continue to apply to past use.
- If one part cannot be enforced, the rest still applies. Not enforcing a part is not giving it up.
- These terms and the disclaimer are the whole agreement about running the app. The MIT licence separately covers the code.

## 15. Contact
Open an issue in the [project repository](https://github.com/DhruvShah-Dev/portfolio-analyzer/issues). Never include your holdings, account numbers or other personal details: issues are public. The author cannot answer questions about what to buy or sell.
