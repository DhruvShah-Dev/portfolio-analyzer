"""Transaction costs and federal capital-gains tax (US stocks)."""
from . import config as C


def trade_cost(value: float, side: str, shares: float = 0.0, commission: float = 0.0) -> float:
    """Estimated cost in USD of one trade: slippage both ways, plus SEC and FINRA fees on sales."""
    c = commission + C.SLIPPAGE * value
    if side.upper() == "SELL":
        c += C.SEC_FEE_SELL * value + min(C.FINRA_TAF_SELL * shares, C.FINRA_TAF_MAX)
    return c


def capital_gains_tax(short: float, long: float) -> float:
    """Tax on realised gains. A net loss in one class offsets a gain in the other."""
    if short < 0 < long:
        long, short = long + short, 0.0
    elif long < 0 < short:
        short, long = short + long, 0.0
    return max(short, 0) * C.ST_RATE + max(long, 0) * C.LT_RATE
