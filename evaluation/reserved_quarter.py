"""Evaluate the frozen policies once complete official quarter archives exist."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.archive import acquire, parse_zip
from features.build_dataset import build_dataset, FEATURE_COLUMNS
from models.xgboost_model import xgboost_model
from . import stopping
from .allocation import monthly, summarize
from .decision_data import ASSETS, CUTOFF, DAY, INTERVAL, OUT, ROOT, paths

END = pd.Timestamp("2026-12-01", tz="UTC")


def millis(stamp):
    return stamp.value // 1_000_000


def scored_days(candles, funding, start, end):
    # Rebuild the prior 12 months of genuinely out-of-fit scores for policy training.
    first = start - pd.DateOffset(months=12)
    days = np.arange(millis(first), millis(end) - DAY, DAY)
    frame = paths(candles, funding, days)
    frame["score"] = np.nan
    samples = build_dataset(candles, funding)
    samples = samples.loc[samples.training_eligible]
    for boundary in pd.date_range(first - pd.DateOffset(months=1), end, freq="MS", inclusive="left"):
        time = samples.signal_time
        train = (time >= millis(boundary - pd.DateOffset(months=12))) & (
            samples.label_end_time < millis(boundary) - INTERVAL)
        test = ((time >= millis(boundary)) & (time < millis(boundary + pd.DateOffset(months=1)))
                & samples.entry_time.isin(days))
        if test.any():
            model = xgboost_model().fit(samples.loc[train, FEATURE_COLUMNS], samples.loc[train, "target"].astype(int))
            frame.loc[samples.loc[test, "entry_time"], "score"] = model.predict_proba(samples.loc[test, FEATURE_COLUMNS])[:, 1]
    return frame


def extended(asset, kind, offline, manifest):
    old = ROOT / "data/cache" / f"{asset}_USDT_USDT" / f"{kind}.parquet"
    history = pd.read_parquet(old)
    if history.timestamp.max() >= millis(CUTOFF):
        raise ValueError("Use the original pre-September cache")
    manifest[str(old.relative_to(ROOT))] = hashlib.sha256(old.read_bytes()).hexdigest()
    frames = [history]
    for month in ("2026-09", "2026-10", "2026-11"):
        item = acquire((asset+"USDT", kind, month, "8h"), ROOT / "work/decision_archives", offline)
        if item["status"] != "ok":
            raise RuntimeError(f"Incomplete reserved inputs: {item['url']} ({item['status']})")
        manifest[item["url"]] = item["sha256"]
        block = parse_zip(item["path"], kind)
        begin = pd.Timestamp(month, tz="UTC")
        finish = begin + pd.DateOffset(months=1)
        # Funding settlement times may have millisecond jitter.
        if kind == "funding":
            interval = block.funding_interval_hours * 3_600_000
            if ((block.timestamp.diff() - interval).abs() > 60_000).any():
                raise ValueError(f"Verify irregular funding interval in {month} before evaluation")
            if block.timestamp.min() > millis(begin)+60_000 or block.timestamp.max()+interval.iloc[-1] < millis(finish)-60_000:
                raise ValueError("Incomplete funding month")
        elif len(block) != (millis(finish)-millis(begin))//INTERVAL:
            raise ValueError("Incomplete candle month")
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if pd.Timestamp.now(tz="UTC") < END:
        raise SystemExit("Reserved quarter still in progress. Await complete November archives.")
    destination = OUT / "reserved_2026Q"
    if destination.exists():
        raise SystemExit(f"Existing evaluation at {destination}")
    manifest = {}
    panel = {}
    for asset in ASSETS:
        candles = extended(asset, "ohlcv", args.offline, manifest)
        funding = extended(asset, "funding", args.offline, manifest)
        panel[asset] = scored_days(candles, funding, CUTOFF, END)
    ledger = monthly(panel, "2026-09-01", "2026-12-01", stopping)
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp) / "quarter"
        stage.mkdir()
        ledger.to_csv(stage / "daily.csv", index=False)
        (stage / "summary.json").write_text(json.dumps(summarize(ledger), indent=2)+"\n")
        (stage / "provenance.json").write_text(json.dumps({"revision":revision,"input_sha256":manifest},indent=2)+"\n")
        stage.rename(destination)


if __name__ == "__main__":
    main()
