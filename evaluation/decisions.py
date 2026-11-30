"""Reproduce the historical decision experiments from the original artifacts."""
import json
from . import stopping, timing_placebo
from .allocation import monthly, summarize
from .decision_data import OUT, daily_panel, inputs


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    predictions, panel = inputs()
    stats = timing_placebo.run(predictions, panel)
    (OUT / "timing.json").write_text(json.dumps(stats, indent=2) + "\n")
    ledger = monthly(daily_panel(predictions, panel), "2023-01-01", "2026-09-01", stopping)
    ledger.to_csv(OUT / "historical_daily.csv", index=False)
    (OUT / "historical.json").write_text(json.dumps(summarize(ledger), indent=2) + "\n")


if __name__ == "__main__":
    main()
