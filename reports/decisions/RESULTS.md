# From forecasts to decisions

Historical development results use the original BTC, ETH and SOL data through August 2026. See the [protocol](PROTOCOL.md) for the policy definitions and reserved evaluation dates.

## How unusual was the winning return?

SOL price-only logistic regression earned 3.87% net and ranked at the 77.5th percentile of its own timing distribution. Enumerating all 5,108 common shifts of the aligned payoff calendar keeps the executed trades, 24-hour holding times, fraction of current equity and joint market history fixed up to phase. The zero shift recovers the original trade counts and net returns for all 33 asset/model pairs. Every hypothetical trade pays both execution costs and the funding on its assigned market interval.

| Search family | At least one positive | Best return at least 3.87% |
|---|---:|---:|
| 12 core asset/model pairs | 84.85% | 60.42% |
| 33 including window variants | 91.56% | 71.87% |

Comparable winners occur frequently under this timing benchmark. Phase shifts compare across market regimes and wrap at the calendar boundary. Their frequencies depend on that assumption.

## How much to allocate and when to exit?

After reserving 2022 for estimation of the first policy, 1,338 complete daily decisions remain from January 2023 through August 2026. Each policy starts with the same capital. All use midnight UTC entries and the existing XGBoost price-plus-funding signal. The CVaR program maximizes estimated mean net return subject to a 0.5% historical daily tail-loss budget. The MDP estimates whether continuing has greater expected net liquidation value at 8h and 16h. All estimates roll monthly with an 8h embargo. See the [daily weights and exits](historical_daily.csv).

| Policy | Net return | Daily max drawdown | Realised 95% expected shortfall | Mean entry exposure | Trades |
|---|---:|---:|---:|---:|---:|
| Fixed 24h | −7.49% | −14.50% | 0.98% | 6.54% | 875 |
| CVaR, fixed 24h | −4.08% | −5.44% | 0.32% | 1.61% | 315 |
| Fixed sizing, MDP exits | −17.79% | −20.70% | 0.81% | 6.54% | 875 |
| Cash | 0% | 0% | 0% | 0% | 0 |

CVaR lost 3.41 percentage points less than the daily control while committing substantially less capital. This comparison cannot attribute the improvement to asset selection alone. With identical entries and sizing, the estimated stopping policy lost 10.30 points more than holding for 24h. Cash had the highest ending equity. Tail risk and drawdowns use daily net equity. Intraday losses can be larger. Assumptions on mark prices, funding availability, execution and survival of the three assets carry over from the original study.

## Reproduce

After the original offline pipeline has produced cached candles, funding and predictions, run these commands from the repository root in the configured environment.

    python -m evaluation.decisions
    python -m pytest tests/test_decisions.py

The reserved quarter is pending complete official monthly archives. Once available, run the command below in a clean checkout with the original historical cache. It validates official checksums, fits only with matured historical labels, records input hashes and writes all policy results together to a new directory under reports/decisions. It excludes positions exiting on or after December 1. Use --offline to read previously downloaded archives.

    python -m evaluation.reserved_quarter
