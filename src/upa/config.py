from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
MODELS = DATA / "models"
LOG = DATA / "log"
UNIVERSE_CSV = DATA / "sp500.csv"
SP500_LIST_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

START_DATE = "2016-01-01"
BENCHMARK = "SPY"            # total return (dividends reinvested), like the stock prices
VIX = "^VIX"
EXTRA_SERIES = {"USD": "DX-Y.NYB", "CRUDE": "CL=F", "TNX": "^TNX"}      # dollar index, WTI oil, 10-year Treasury yield

TRADING_DAYS = 252
RISK_FREE = 0.04             # annual, T-bill proxy
HORIZONS = (1, 5, 21, 63)    # trading days

# Trading costs. US brokers charge no commission on listed stocks; the real cost is spread and slippage.
ONE_WAY_COST = 0.0010        # used by every daily backtest: 10 bps each way
SLIPPAGE = 0.0005            # used for the trade list on the Optimize page
SEC_FEE_SELL = 20.60 / 1e6   # Section 31, on sales (verify: the SEC resets it)
FINRA_TAF_SELL = 0.000195    # per share sold
FINRA_TAF_MAX = 9.79

# Federal capital gains tax (approximate; ignores state tax and the 3.8% NIIT)
ST_RATE = 0.24               # short-term gains are taxed as income; 24% bracket assumed
LT_RATE = 0.15               # held over one year; 0%, 15% or 20% depending on income
