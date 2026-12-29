# Security notes

Built for one person on one computer.

| Risk | Control | Where |
|---|---|---|
| Someone on the network opens the app | Server listens on 127.0.0.1 only, XSRF protection on | `.streamlit/config.toml` |
| A bad CSV or Excel file | 5 MB and 50,000-row limits, a size check before unzipping, symbol allow-list, number limits | `src/upa/portfolio.py`, `tests/test_security.py` |
| Formulas in an exported CSV run in Excel | Text cells starting with `= + - @` are neutralized | `csv_safe` |
| A swapped model file runs code when loaded | SHA-256 checked before every load; deep models load weights only | `src/upa/safeio.py`, `src/upa/dl/train.py` |
| Holdings end up on GitHub | All of `data/` is git-ignored | `.gitignore` |
| Error pages leak details | Error details hidden in the browser | `.streamlit/config.toml` |

**Not covered:** there is no login and no encryption. Anyone who can use your computer account can read `data/portfolio.csv`. A checksum detects a changed file, not an attacker who also changes the checksum. Do not put the app on the internet as it is.

Before uploading a broker file, remove account numbers and other personal columns. The app keeps only date, symbol, side, shares and price.
