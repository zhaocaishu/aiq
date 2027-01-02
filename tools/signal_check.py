"""Diagnose PPNet scores from the signal close through the fifth VWAP."""

import argparse
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    root = Path(__file__).resolve().parents[1]
    libs = str(root / "aiq/ops/libs")
    # Prefer the checkout only when this interpreter can find both extensions.
    if all(PathFinder.find_spec(name, [libs]) for name in ("rolling", "expanding")):
        sys.path.insert(0, str(root))

from aiq.dataset.handler import Alpha158
from aiq.dataset.loader import DataLoader
from aiq.evaluation.risk import RiskEvaluator
from aiq.utils.workflow import load_predictions


MARKET = "000906.SH"
KEYS = ["Date", "Instrument"]
SCORE = "PRED_RET_5D"
RISK = RiskEvaluator(top_k=30)
STAGES = {
    "CLOSE_1": "Close->1",
    "VWAP_1_2": "1->2",
    "VWAP_2_3": "2->3",
    "VWAP_3_4": "3->4",
    "VWAP_4_5": "4->5",
    "RET_5D": "1->5",
}
METRICS = ["RankIC", "ResidualRankIC", "Top30ExcessBp", "SpreadBp", "Top30ResidualBp"]


def _check_pool(panel, members, quotes, calendar):
    """Reproduce PPNet's eligibility rules using only information through T."""
    # Alpha158 excludes three months after listing. TSDataset counts
    # calendar rows after that point, including intervening suspensions.
    first = quotes.groupby("Instrument").agg({"Date": "min", "List_date": "first"})
    listed = pd.to_datetime(first["List_date"]) + pd.DateOffset(months=3)
    first_day = np.maximum(
        calendar.searchsorted(first["Date"]),
        calendar.searchsorted(listed.dt.strftime("%Y-%m-%d")),
    )
    first_day = pd.Series(first_day, index=first.index)
    eligible = quotes["Is_suspend"].eq(0) & quotes["Is_st"].eq(0)
    pool = members[KEYS].merge(quotes.loc[eligible, KEYS], on=KEYS, validate="1:1")
    history = calendar.get_indexer(pool["Date"]) - pool["Instrument"].map(first_day) + 1
    actual = pd.MultiIndex.from_frame(panel[KEYS])
    # Historical PPNet runs used either 10 or 20 input sessions.
    for length in (10, 20):
        expected = pd.MultiIndex.from_frame(pool.loc[history >= length])
        if len(expected) == len(actual) and actual.isin(expected).all():
            return
    raise ValueError(
        f"Expected the full PPNet pool. Missing {expected.difference(actual)[:3].tolist()}, "
        f"unexpected {actual.difference(expected)[:3].tolist()} for 20 input sessions."
    )


def _add_returns(panel, quotes, dates):
    """Shift on market sessions, including gaps and dates after index removal."""
    _, _, vwap = Alpha158._get_trading_data(quotes)
    adj = quotes["Adj_factor"]
    adj = adj.where(np.isfinite(adj) & adj.gt(0))
    keys = pd.MultiIndex.from_frame(quotes[KEYS])
    prices = pd.Series((vwap * adj).to_numpy(), index=keys).unstack().reindex(dates)
    rows = prices.index.get_indexer(panel["Date"])
    cols = prices.columns.get_indexer(panel["Instrument"])
    close = pd.Series((quotes["Close"] * adj).to_numpy(), index=keys)
    close = close.reindex(pd.MultiIndex.from_frame(panel[KEYS]))
    entries = [close.where(np.isfinite(close) & close.gt(0)).to_numpy()]
    entries += [prices.shift(-i).to_numpy()[rows, cols] for i in range(1, 6)]
    for i, label in enumerate(list(STAGES)[:-1]):
        panel[label] = entries[i + 1] / entries[i] - 1
    expected = entries[5] / entries[1] - 1
    expected[~np.isfinite(prices.to_numpy()[rows, cols])] = np.nan
    # Original labels are stored as float32. Missing endpoints must also agree.
    match = np.isclose(panel["RET_5D"], expected, rtol=1e-6, atol=1e-7, equal_nan=True)
    if not match.all():
        i = np.flatnonzero(~match)[0]
        row = panel.iloc[i]
        raise ValueError(
            f"{row.Date} {row.Instrument}: RET_5D={row.RET_5D}, expected {expected[i]} "
            f"from adjusted VWAP ({(~match).sum()} mismatches)."
        )


def _market_state(benchmark, dates):
    """Classify the market at T using only closing prices through T."""
    close = benchmark.set_index("Date")["Close"].reindex(dates)
    trend = close.pct_change(20, fill_method=None)
    returns = close.pct_change(fill_method=None)
    short, long = returns.rolling(20).std(), returns.rolling(60).std()
    direction = pd.Series(np.where(trend >= 0, "Up", "Down"), index=dates)
    state = direction + np.where(short > long, "/VolExpanding", "/VolContracting")
    return state.where(trend.notna() & long.notna(), "Unknown")


def load_panel(data: Path, predictions: Path):
    """Return all scored rows with raw risks and labels, plus the full calendar."""
    panel = load_predictions(predictions, ["RET_5D"])[KEYS + ["RET_5D", SCORE]]
    calendar = pd.Index(sorted(DataLoader.load_calendar(str(data))))
    start, end = panel["Date"].min(), panel["Date"].max()
    left, right = calendar.searchsorted([start, end])
    if not calendar.is_unique or set(panel["Date"]) != set(calendar[left : right + 1]):
        raise ValueError(
            "Expected predictions for every trading day in the file's range."
        )
    if right + 5 >= len(calendar):
        raise ValueError(f"Trading calendar must extend five sessions past {end}.")
    if panel.groupby("Date").size().min() < 2 * RISK.top_k:
        raise ValueError("Top60 diagnostics require at least 60 scores per day.")
    dates = calendar[max(0, left - 60) : right + 6]
    members = DataLoader.load_instruments(str(data), MARKET, start, end)
    if members is None or members.empty:
        raise ValueError(f"Missing daily {MARKET} members.")
    stocks = sorted(members["Instrument"].unique())
    quotes = DataLoader.load_instruments_features(
        str(data), stocks, dates[0], dates[-1]
    )
    benchmark = DataLoader.load_market_features(
        str(data), MARKET, start_time=dates[0], end_time=end
    )
    if quotes.empty or benchmark is None or benchmark.empty:
        raise ValueError("Missing daily stock or benchmark quotes.")
    if not quotes[["Is_st", "Is_suspend"]].isin([0, 1]).all().all():
        raise ValueError("Expected binary Is_st and Is_suspend flags.")
    _check_pool(panel, members, quotes, calendar)
    _add_returns(panel, quotes, dates)
    history = dates[dates <= end]
    panel["MarketState"] = panel["Date"].map(_market_state(benchmark, history))
    risks = RISK.prepare_features(quotes, benchmark, history)
    return panel.merge(risks, on=KEYS, how="left", validate="1:1"), calendar.tolist()


def _styles(day):
    styles = day[list(RISK.ATTRIBUTION_FACTORS)].replace([np.inf, -np.inf], np.nan)
    return styles.apply(RISK._standardize)


def _residual(day, label, styles):
    # RiskEvaluator._attribution reports means only. Keep the same OLS design
    # here to retain the stock-level residuals for feature diagnostics.
    result = np.full(len(day), np.nan)
    valid = (
        styles.notna().all(axis=1) & day["INDUSTRY"].notna() & np.isfinite(day[label])
    )
    if valid.sum() < max(RISK.min_regression_size, 2 * RISK.top_k):
        return result
    industry = pd.get_dummies(day.loc[valid, "INDUSTRY"], drop_first=True, dtype=float)
    z = styles.loc[valid]
    z = z.loc[:, z.std(ddof=0) > 1e-12]
    y = day.loc[valid, label].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(y)), industry.to_numpy(), z.to_numpy()])
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank == x.shape[1] and rank < len(y):
        result[valid.to_numpy()] = y - x @ coef
    return result


def daily_residual(day: pd.DataFrame, label: str) -> np.ndarray:
    """Return OLS residuals in input order, with NaN outside the fit."""
    return _residual(day, label, _styles(day))


def _summary(daily, period):
    grouped = daily.groupby([period.rename("Period"), "Stage"], sort=False)
    summary = grouped.mean(numeric_only=True)
    summary["Days"] = grouped.size()
    return summary.join(grouped[METRICS].count().add_suffix("Days")).reset_index()


def run_signal_check(panel: pd.DataFrame, output: Path) -> pd.Series:
    """Write equal-date summaries and return 1->5 residuals in raw return units."""
    rows = []
    residuals = pd.Series(np.nan, index=panel.index, name="Residual_RET_5D")
    for date, day in panel.groupby("Date", sort=True):
        # Fix both baskets before examining any forward returns or risks.
        day = day.sort_values([SCORE, "Instrument"], ascending=[False, True])
        styles = _styles(day)
        for label, stage in STAGES.items():
            y = day[label]
            top, following = y.iloc[:30], y.iloc[30:60]
            resid = pd.Series(_residual(day, label, styles), index=day.index)
            if label == "RET_5D":
                residuals.loc[day.index] = resid
            rows.append(
                dict(
                    Date=date,
                    MarketState=day["MarketState"].iat[0],
                    Stage=stage,
                    Stocks=len(day),
                    RankIC=RISK._corr(day[SCORE], y),
                    ResidualRankIC=RISK._corr(day[SCORE], resid)
                    if resid.std(ddof=0) > 1e-12
                    else np.nan,
                    Top30ExcessBp=(top.mean() - y.mean()) * 1e4,
                    SpreadBp=(top.mean() - following.mean()) * 1e4
                    if len(following) == 30
                    else np.nan,
                    Top30ResidualBp=(resid.iloc[:30].mean() - resid.mean()) * 1e4,
                    PoolCoverage=y.notna().mean(),
                    Top30Coverage=top.notna().mean(),
                    Next30Coverage=following.notna().mean(),
                    ResidualCoverage=resid.notna().mean(),
                    Top30ResidualCoverage=resid.iloc[:30].notna().mean(),
                )
            )
    daily = pd.DataFrame(rows)
    monthly = _summary(daily, daily["Date"].str[:7])
    yearly = _summary(daily, daily["Date"].str[:4])
    overall = _summary(daily, pd.Series("All", index=daily.index))
    yearly = pd.concat([yearly, overall], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output / "signal_daily.csv", index=False)
    monthly.to_csv(output / "signal_monthly.csv", index=False)
    yearly.to_csv(output / "signal_yearly.csv", index=False)
    states = _summary(daily, daily["MarketState"]).rename(
        columns={"Period": "MarketState"}
    )
    states.to_csv(output / "signal_state.csv", index=False)
    columns = ["Period", "Stage", "Days", *METRICS, "Top30Coverage", "ResidualCoverage"]
    print(yearly[columns].to_string(index=False, float_format="{:.4f}".format))
    return residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("checkpoints/predictions.csv")
    )
    parser.add_argument("--data", type=Path, default=Path("/mnt/datadisk0/cn_data/"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/diagnostics"))
    args = parser.parse_args()
    panel, _ = load_panel(args.data, args.predictions)
    with threadpool_limits(limits=1, user_api="blas"):
        run_signal_check(panel, args.output)
    print(f"Reports: {args.output}")


if __name__ == "__main__":
    main()
