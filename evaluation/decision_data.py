"""Per-dollar outcomes for all legal exits, with observable state at each decision."""
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.cost_model import Costs
from backtest.engine import INTERVAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/decisions"
ASSETS = ("BTC", "ETH", "SOL")
DAY = 3 * INTERVAL
CUTOFF = pd.Timestamp("2026-09-01", tz="UTC")


def paths(candles, funding, entries, costs=Costs()):
    candles = candles.sort_values("timestamp").set_index("timestamp")
    funding = funding.sort_values("timestamp")
    times = candles.index.to_numpy()
    if np.any(np.diff(times) != INTERVAL) or funding.timestamp.duplicated().any():
        raise ValueError("Incomplete candle grid or duplicate settlements")
    closes = times + INTERVAL - 1
    settlement = funding.timestamp.to_numpy()
    marks = np.searchsorted(closes, settlement, side="right") - 1
    # The first settlement can precede the first candle close. It must fall
    # outside all evaluated holdings.
    if np.any((marks < 0) & (settlement > min(entries))):
        raise ValueError("Missing historical funding mark")
    rates = funding.funding_rate.to_numpy()
    cash = np.r_[0., np.cumsum(rates * candles.close.to_numpy()[marks.clip(0)])]
    entry_price = candles.loc[entries, "open"].to_numpy()
    basis = entry_price * (1 + costs.slippage) * (1 + costs.fee)
    start = settlement.searchsorted(entries, side="right")
    frame = pd.DataFrame(index=entries)
    for stage in (1, 2, 3):
        end = entries + stage * INTERVAL
        proceeds = candles.loc[end, "open"].to_numpy() * (1 - costs.slippage) * (1 - costs.fee)
        paid = cash[settlement.searchsorted(end, side="right")] - cash[start]
        frame[f"net{stage}"] = (proceeds - paid) / basis - 1
        available = settlement.searchsorted(end - 1 - 60_000, side="right") - 1
        if (available < 0).any():
            raise ValueError("Missing observable funding state")
        up = candles.loc[end - INTERVAL, "close"].to_numpy() >= entry_price
        frame[f"state{stage}"] = 2 * (rates[available] >= 0).astype(int) + up
    return frame


def inputs():
    predictions = pd.read_parquet(ROOT / "reports/ml_research/oos_predictions.parquet")
    if predictions.label_end_time.max() >= CUTOFF.value // 1_000_000:
        raise ValueError("Historical experiment expects the original pre-September inputs")
    entries = np.arange(int(predictions.entry_time.min()), int(predictions.entry_time.max()) + 1, INTERVAL)
    panel = {}
    for asset in ASSETS:
        folder = ROOT / "data/cache" / f"{asset}_USDT_USDT"
        panel[asset] = paths(pd.read_parquet(folder / "ohlcv.parquet"),
                             pd.read_parquet(folder / "funding.parquet"), entries)
    return predictions, panel


def daily_panel(predictions, panel):
    scores = predictions[predictions.model == "xgb_funding"].pivot(
        index="entry_time", columns="asset", values="probability")
    days = scores.index[(scores.index % DAY == 0)].to_numpy(dtype=np.int64)
    # Missing model scores make that asset ineligible. Keep its market scenario.
    if np.any(np.diff(days) != DAY):
        raise ValueError("Missing daily observations")
    return {asset: panel[asset].loc[days].assign(score=scores[asset].reindex(days).to_numpy())
            for asset in ASSETS}
