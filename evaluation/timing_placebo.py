"""Exact distribution over common circular timing offsets via cross-correlation."""
import json
import numpy as np
from .decision_data import ASSETS, DAY, OUT, ROOT, inputs

CORE = {"logreg_price", "logreg_funding", "xgb_price", "xgb_funding"}


def entry_mask(scores, grid):
    mask = np.zeros(len(grid))
    free_at = grid[0]
    for entry in scores.loc[scores.probability >= .55, "entry_time"].sort_values():
        if entry >= free_at:
            mask[grid.searchsorted(entry)] = 1
            free_at = entry + DAY
    return mask


def rotations(mask, returns):
    log_factors = np.log1p(.1 * returns)
    return np.expm1(np.fft.irfft(np.conj(np.fft.rfft(mask)) * np.fft.rfft(log_factors), n=len(mask)))


def run(predictions, panel):
    reference = json.loads((ROOT / "reports/ml_research/backtest_summary.json").read_text())["strategies"]
    draws = {}
    core = []
    for (asset, model), group in predictions.groupby(["asset", "model"]):
        if model == "dummy":
            continue
        grid = panel[asset].index.to_numpy()
        mask = entry_mask(group, grid)
        key = f"{asset}_{model}"
        draws[key] = rotations(mask, panel[asset].net3.to_numpy())
        observed = reference[key + "_net"]["metrics"]
        assert mask.sum() == observed["trade_count"]
        np.testing.assert_allclose(draws[key][0], observed["total_return"], atol=1e-9)
        if model in CORE:
            core.append(key)
    winner = draws["SOL_logreg_price"]
    result = {"offsets": len(winner), "sol_observed_return": winner[0],
              "sol_percentile": float(np.mean(winner <= winner[0] + 1e-12))}
    for name, keys in [("core", core), ("extended", list(draws))]:
        maxima = np.max([draws[key] for key in keys], axis=0)
        result[name] = {"count":len(keys), "observed_max":maxima[0],
                        "prob_any_profit":np.mean(maxima > 0),
                        "prob_match_observed_max":np.mean(maxima >= maxima[0] - 1e-12)}
    return result


if __name__ == "__main__":
    (OUT / "timing.json").write_text(json.dumps(run(*inputs()), indent=2) + "\n")
