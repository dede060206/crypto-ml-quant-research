"""Daily long/cash portfolios, historical conditional means and CVaR LP."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, hstack, vstack, csr_matrix
from .decision_data import ASSETS, DAY, INTERVAL


def allocate(scenarios, means, eligible, risk=.005):
    n, assets = scenarios.shape
    if not np.any(eligible & (means > 0)):
        return np.zeros(assets)
    # For each scenario i, u_i >= -r_i @ w - z, where z is the loss quantile.
    losses = hstack([-csr_matrix(scenarios), -np.ones((n, 1)), -eye(n)])
    limits = csr_matrix([np.r_[np.ones(assets), 0, np.zeros(n)],
                         np.r_[np.zeros(assets), 1, np.full(n, 1 / (.05 * n))]])
    lp = linprog(np.r_[-means, 0, np.zeros(n)], A_ub=vstack([losses, limits]),
                 b_ub=np.r_[np.zeros(n), .30, risk],
                 bounds=[(0, .10 if flag else 0) for flag in eligible] + [(None, None)] + [(0, None)] * n,
                 method="highs")
    if not lp.success:
        raise RuntimeError(lp.message)
    return lp.x[:assets]


def monthly(panel, start, end, stopping=None):
    days = panel[ASSETS[0]].index.to_numpy()
    score = np.column_stack([panel[a].score for a in ASSETS])
    returns = np.column_stack([panel[a].net3 for a in ASSETS])
    eligible = score >= .55
    ledger = []
    for month in pd.date_range(start, end, freq="MS", inclusive="left", tz="UTC"):
        boundary = month.value // 1_000_000
        train = (days >= (month - pd.DateOffset(months=12)).value // 1_000_000) & (days + DAY < boundary - INTERVAL)
        if train.sum() < 300:
            raise ValueError("Insufficient daily training history")
        history = returns[train]
        selected = eligible[train]
        means = ((history * selected).sum(axis=0) + 20 * history.mean(axis=0)) / (selected.sum(axis=0) + 20)
        weights = {}
        policies = [stopping.fit(panel[a].iloc[train & eligible[:, k]]) for k,a in enumerate(ASSETS)] if stopping else []
        test = (days >= boundary) & (days < (month + pd.DateOffset(months=1)).value // 1_000_000)
        for i in np.flatnonzero(test):
            flags = eligible[i]
            key = tuple(flags)
            if key not in weights:
                weights[key] = allocate(history, means, flags)
            control = .1 * flags
            candidates = [("fixed", control, returns[i]), ("cvar", weights[key], returns[i])]
            if stopping:
                stopped = [stopping.exit_stage(policy, panel[a].iloc[i]) for a,policy in zip(ASSETS,policies)]
                outcomes = np.array([panel[a].iloc[i][f"net{stage}"] for a,stage in zip(ASSETS,stopped)])
                candidates.append(("mdp", control, outcomes))
            for name, w, rewards in candidates:
                row = dict(day=pd.Timestamp(days[i], unit="ms", tz="UTC"), policy=name,
                           net_return=w @ rewards, exposure=w.sum(), trades=int((w > 1e-10).sum()))
                for k, asset in enumerate(ASSETS):
                    row[asset] = w[k]
                    row[asset + "_hours"] = (8 * stopped[k] if name == "mdp" else 24) if w[k] > 1e-10 else 0
                ledger.append(row)
    return pd.DataFrame(ledger)


def summarize(ledger):
    rows = {}
    for name, group in ledger.groupby("policy"):
        daily = group.net_return.to_numpy()
        equity = np.r_[1, np.cumprod(1 + daily)]
        losses = np.sort(-daily)[::-1]
        tail = .05 * len(losses)
        count = int(tail)
        es = (losses[:count].sum() + (tail-count)*losses[count]) / tail
        rows[name] = dict(days=len(daily), total_return=equity[-1]-1,
                          daily_drawdown=(equity/np.maximum.accumulate(equity)-1).min(),
                          daily_es95=es, mean_entry_exposure=group.exposure.mean(), trades=int(group.trades.sum()))
    rows["cash"] = dict(days=len(daily), total_return=0., daily_drawdown=0., daily_es95=0., mean_entry_exposure=0., trades=0)
    return rows
