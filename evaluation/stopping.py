"""Tabular Bellman recursion for liquidation at 8h, 16h or 24h."""
import numpy as np


def fit(training):
    # Value is the expected improvement over liquidating now. Exiting has
    # value zero. At 24h exit is mandatory, so terminal excess value is zero.
    values = np.zeros(4)
    rules = {}
    for stage in (2, 1):
        state = training[f"state{stage}"].to_numpy(dtype=int)
        rewards = (training[f"net{stage+1}"] - training[f"net{stage}"]).to_numpy()
        following = (training["state2"].to_numpy(dtype=int) if stage == 1
                     else np.zeros(len(training), dtype=int))
        continuation = np.zeros(4)
        for bucket in range(4):
            sample = state == bucket
            if sample.sum() < 15:
                sample = np.ones(len(training), dtype=bool)
            if sample.any():
                transitions = np.bincount(following[sample], minlength=4) / sample.sum()
                continuation[bucket] = rewards[sample].mean() + transitions @ values
        rules[stage] = continuation >= 0
        values = np.maximum(continuation, 0)
    return rules


def exit_stage(policy, row):
    for stage in (1, 2):
        if not policy[stage][int(row[f"state{stage}"])]:
            return stage
    return 3
