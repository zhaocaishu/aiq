"""Screen price shocks using out-of-sample PPNet forecasts and local stock CSVs.

Signals use information through the close. All returns are before costs.
The Ridge comparisons are diagnostic only and never change PPNet predictions.
Factor quintiles use ranks adjusted for the preceding group's controls.
Head comparisons always rerank the same 60 stocks and select 30.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

if __package__:
    from . import feature_check, signal_check
else:
    import feature_check
    import signal_check


LOGGER = logging.getLogger(__name__)
LOADER = signal_check.DataLoader
SCORE = signal_check.SCORE
K = signal_check.RISK.top_k
RESPONSE = ["CS_HF_UP_SHOCK_RESPONSE", "CS_HF_DOWN_SHOCK_RESPONSE"]
CONTINUATION = ["CS_SHOCK_CONTINUATION_1D", "CS_SHOCK_CONTINUATION_2D"]
ACTIVITY = "CS_HF_POST_SHOCK_AMT_RATIO"
FACTORS = RESPONSE + CONTINUATION + [ACTIVITY]
# Five-minute bars are labelled by their end time.
MINUTES = np.r_[575:691:5, 785:901:5]
STARTS = np.r_[0:18, 24:42]
LOOKBACK = 20


def intraday(path, dates):
    """Build 36 same-session windows, retaining the full trading value ratios."""
    bars = pd.read_csv(
        path, usecols=["Trade_time", "Open", "Close", "AMount"], dtype={"Trade_time": str}
    )
    bars = bars.loc[bars.Trade_time.between(dates[0], dates[-1] + " 23:59:59")].copy()
    ts = pd.to_datetime(bars.pop("Trade_time"))
    bars.index = pd.MultiIndex.from_arrays([ts.dt.normalize(), ts.dt.hour * 60 + ts.dt.minute])
    bars = bars.loc[~bars.index.duplicated(keep=False)]
    grid = pd.MultiIndex.from_product([pd.to_datetime(dates), MINUTES])
    bars = bars.reindex(grid)
    close = bars.Close.to_numpy().reshape(-1, 48)
    opening = bars.Open.to_numpy()[::48, None]
    amount = pd.DataFrame(bars.AMount.to_numpy().reshape(-1, 48))
    complete = (
        np.isfinite(close).all(axis=1)
        & (close > 0).all(axis=1)
        & np.isfinite(opening[:, 0])
        & (opening[:, 0] > 0)
        & np.isfinite(amount).all(axis=1).to_numpy()
        & amount.ge(0).all(axis=1).to_numpy()
    )
    history = amount.where(amount > 0).shift(1)
    ratio = amount / history.rolling(LOOKBACK, min_periods=15).median()
    # Each subsequent bar has its own historical time-of-day baseline.
    post = np.log((1 + ratio) / 2).T.rolling(6).mean().T.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        previous = np.concatenate([opening, close[:, :-1]], axis=1)
        start = close[:, STARTS]
        values = np.stack(
            [
                start / previous[:, STARTS] - 1,
                close[:, STARTS + 6] / start - 1,
                close[:, -1:] / start - 1,
                ratio.to_numpy()[:, STARTS],
                post[:, STARTS + 6],
            ],
            axis=1,
        )
    values[~complete] = np.nan
    return values


def peer_excess(values, industry, members):
    """Use at least two other valid members of the event-day industry."""
    frame = pd.DataFrame(values)
    reference = frame.where(members[:, None] & np.isfinite(values))
    groups = reference.groupby(industry, sort=False)
    count = groups.transform("count") - reference.notna().astype(int)
    total = groups.transform("sum") - reference.fillna(0)
    return (frame - total / count.where(count >= 2)).to_numpy()


def weighted_response(response, weights):
    valid = np.isfinite(response) & np.isfinite(weights)
    weights = np.where(valid, weights, 0)
    total = weights.sum(axis=1)
    return np.nansum(response * weights, axis=1) / np.where(total > 0, total, np.nan)


def daily_events(bars, industry, members, history):
    """Keep the original response factors as controls for the new event features."""
    ret, response, to_close, ratio, post = bars.transpose(1, 0, 2)
    changes = np.concatenate([ret, response, to_close], axis=1)
    x, y, end = np.split(peer_excess(changes, industry, members), 3, axis=1)
    weight = (ratio - 1).clip(min=0)
    events = {"CS_HF_UP_SHOCK_RET": weighted_response(response, weight * (ret > 0))}
    for side, sign in (("UP", 1), ("DOWN", -1)):
        name = f"CS_HF_{side}_SHOCK_EXCESS_RET"
        w = weight * (sign * x > 0)
        events[name] = weighted_response(y, w)
        events[name + "_TO_CLOSE"] = weighted_response(end, w)

    # The 13:05 return includes the lunch gap. Exclude it from new events.
    impact = np.abs(x) * np.log1p(weight)
    impact[:, MINUTES[STARTS] == 785] = np.nan
    impact = np.where(np.isfinite(impact), impact, 0)
    rows = np.arange(len(x))
    slot = impact.argmax(axis=1)
    observed = impact[rows, slot] > 0
    shock = np.where(observed, x[rows, slot], np.nan)
    direction = np.sign(shock)
    # Use only the past 20 calendar sessions at the selected clock time.
    past = np.abs(history[:, rows, slot])
    scale = pd.DataFrame(past).median().to_numpy()
    scale = np.where(np.isfinite(past).sum(axis=0) >= 15, scale, np.nan)
    q = y[rows, slot] / (np.abs(shock) + np.maximum(scale, 1e-4))
    events.update(
        ShockReturn=shock,
        ShockSize=np.abs(shock),
        Direction=direction,
        LogAmount=np.where(observed, np.log1p(weight[rows, slot]), np.nan),
    )
    events[RESPONSE[0]] = np.where(direction > 0, q, np.nan)
    events[RESPONSE[1]] = np.where(direction < 0, q, np.nan)
    events[ACTIVITY] = np.where(observed, post[rows, slot], np.nan)
    return events, x


def extract_events(data, panel, calendar):
    """Load each stock once, including warmup and history before index entry."""
    first, last = calendar.get_indexer([panel.Date.min(), panel.Date.max()])
    dates = calendar[max(0, first - LOOKBACK - 2) : last + 1]
    if len(dates) < last - first + 1 + LOOKBACK + 2:
        raise ValueError("Need 22 trading sessions before the first prediction.")
    members = LOADER.load_instruments(str(data), signal_check.MARKET, dates[0], dates[-1])
    members = members.assign(member=True).pivot(
        index="Date", columns="Instrument", values="member"
    )
    stocks = members.columns
    member = members.reindex(dates).eq(True).to_numpy(dtype=bool)
    bars = np.full((*member.shape, 5, len(STARTS)), np.nan, dtype=np.float32)
    industry, close, vwap, intraday_ret = np.full((4, *member.shape), np.nan)
    columns = [
        "Instrument",
        "Date",
        "Is_st",
        "Is_suspend",
        "Ind_class_l1",
        "Adj_factor",
        "Open",
        "Close",
        "Volume",
        "AMount",
    ]
    missing = []
    for j, code in enumerate(stocks):
        if j % 100 == 0:
            LOGGER.info("Reading daily and five-minute bars: %d/%d", j, len(stocks))
        quotes = LOADER.load_instrument_features(
            str(data), code, start_time=dates[0], end_time=dates[-1], columns=columns
        )
        if quotes is None or quotes.empty:
            missing.append(code)
            continue
        quotes = quotes.loc[quotes.Is_suspend.eq(0) & quotes.Is_st.eq(0)].copy()
        _, _, quotes["VWAP"] = signal_check.Alpha158._get_trading_data(quotes)
        quotes = quotes.set_index("Date").reindex(dates)
        adj = quotes.Adj_factor.where(quotes.Adj_factor > 0)
        industry[:, j] = quotes.Ind_class_l1
        close[:, j] = quotes.Close.where(quotes.Close > 0) * adj
        vwap[:, j] = quotes.VWAP * adj
        intraday_ret[:, j] = quotes.Close / quotes.Open.where(quotes.Open > 0) - 1
        path = data / "features" / "stock" / "5min" / f"{code}.csv"
        if path.is_file():
            bars[:, j] = intraday(path, dates)
        else:
            missing.append(code)
    if missing:
        LOGGER.warning(
            "Missing quotes for %d stocks, e.g. %s. Keeping scored rows.",
            len(missing),
            missing[:5],
        )

    frames = []
    directions = np.full(member.shape, np.nan)
    for t, date in enumerate(dates):
        # Reuse the five-minute return buffer for the lagged industry-relative scale.
        events, x = daily_events(
            bars[t], industry[t], member[t], bars[max(t - LOOKBACK, 0) : t, :, 0]
        )
        bars[t, :, 0] = x
        directions[t] = events["Direction"]
        if t < LOOKBACK + 2:
            continue
        d = t - 2
        # Both legs are observable at T. Cohort and industry are fixed on T-2.
        legs = np.column_stack([vwap[t - 1] / close[d] - 1, vwap[t] / vwap[t - 1] - 1])
        r1, r2 = peer_excess(legs, industry[d], member[d]).T
        events.update(
            DayReturn=close[t] / close[t - 1] - 1,
            IntradayReturn=intraday_ret[t],
            LagDirection=directions[d],
            FirstLeg=r1,
            SecondLeg=r2,
        )
        events[CONTINUATION[0]] = directions[d] * r1
        events[CONTINUATION[1]] = directions[d] * r2
        frame = pd.DataFrame(events, index=stocks)
        frames.append(frame.loc[member[t]].assign(Date=date).reset_index())
    features = pd.concat(frames, ignore_index=True)
    return panel.merge(features, on=signal_check.KEYS, how="left", validate="1:1")


def design_matrix(panel):
    """Control for ordinary returns before testing their interaction with direction."""
    old = [col for col in panel if col.startswith("CS_HF_") and col not in FACTORS]
    controls = [
        SCORE,
        *signal_check.RISK.FACTORS,
        *old,
        "DayReturn",
        "IntradayReturn",
        "ShockReturn",
        "ShockSize",
        "LogAmount",
        "Direction",
        "LagDirection",
        "FirstLeg",
        "SecondLeg",
    ]
    values = panel[controls + FACTORS]
    dates = panel.Date
    by_day = values.groupby(dates)
    std = by_day.transform("std", ddof=0)
    z = (values - by_day.transform("mean")) / std.where(std > 1e-12)
    z = z.clip(-3, 3).fillna(0)
    # Missing observations must not remove a name from the original top 60.
    flags = values[FACTORS].notna().add_prefix("Has_")
    industry = pd.get_dummies(panel.INDUSTRY, dummy_na=True, dtype=float)
    base = pd.concat([z[controls], flags, industry], axis=1)
    interactions = z[RESPONSE].mul(z[ACTIVITY], axis=0)
    x = pd.concat([base, z[FACTORS], interactions], axis=1).to_numpy(dtype=np.float64)
    n = base.shape[1]
    sizes = {"A": n, "B": n + 2, "C1": n + 3, "C": n + 4, "D": x.shape[1]}
    return x, {group: np.arange(size) for group, size in sizes.items()}, controls


def conditional_ranks(values, controls):
    """Project ranks on the same complete observations for both variables."""
    result = np.full(values.shape, np.nan)
    valid = np.isfinite(values).all(axis=1)
    if valid.sum() < 3:
        return result
    x = np.column_stack([np.ones(valid.sum()), controls[valid]])
    ranks = rankdata(values[valid], axis=0) / valid.sum()
    coef, _, rank, _ = np.linalg.lstsq(x, ranks, rcond=None)
    if valid.sum() >= rank + 10:
        residuals = ranks - x @ coef
        residuals[:, residuals.std(axis=0) < 1e-10] = np.nan
        result[valid] = residuals
    return result


def rank_ic(factor, returns, controls=None):
    pair = np.column_stack([factor, returns])
    if controls is None:
        pair = pair[np.isfinite(pair).all(axis=1)]
        if len(pair) < 3:
            return np.nan
        pair = rankdata(pair, axis=0)
    else:
        pair = conditional_ranks(pair, controls)
        pair = pair[np.isfinite(pair).all(axis=1)]
        if not len(pair):
            return np.nan
    a, b = (pair - pair.mean(axis=0)).T
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / denom if denom > 1e-10 else np.nan


def screen(panel, x, groups, controls, output):
    """Screen each factor on its own support before the rolling comparisons."""
    rows, cells, correlations = [], [], []
    for date, day in panel.groupby("Date", sort=True):
        styles = signal_check._styles(day)
        residuals = pd.DataFrame(
            {
                stage: signal_check._residual(day, label, styles)
                for label, stage in signal_check.STAGES.items()
            },
            index=day.index,
        )
        panel.loc[day.index, "Residual"] = residuals["1->5"]
        returns = day[list(signal_check.STAGES)].rename(columns=signal_check.STAGES)
        head = day[SCORE].nlargest(2 * K).index
        key = dict(Date=date, MarketState=day.MarketState.iat[0])
        # Define portfolios before consulting any future return coverage.
        for name in FACTORS:
            values = day[name]
            valid = values.notna()
            # Control the second leg for the first, and activity for both responses.
            base = {CONTINUATION[0]: "B", CONTINUATION[1]: "C1", ACTIVITY: "C"}.get(name, "A")
            design = x[day.index, : len(groups[base])]
            adjusted = conditional_ranks(values.to_numpy()[:, None], design)[:, 0]
            ranks = pd.Series(adjusted, index=day.index).rank(pct=True)
            buckets = np.ceil(5 * ranks)
            corr = day.loc[valid, controls + [name]].corr(method="spearman")
            correlations.append(dict(Date=date, Factor=name, **corr[name].drop(name)))
            for stage in residuals:
                raw, resid = returns[stage], residuals[stage]
                observed = valid & resid.notna()
                quantiles = resid.groupby(buckets).mean().reindex(range(1, 6)) * 1e4
                rows.append(
                    dict(
                        **key,
                        Factor=name,
                        Stage=stage,
                        Stocks=int(valid.sum()),
                        Coverage=valid.mean(),
                        HeadCoverage=valid.loc[head].mean(),
                        ResidualStocks=int(observed.sum()),
                        RankIC=rank_ic(values, raw),
                        ResidualRankIC=rank_ic(values, resid),
                        PartialRankIC=rank_ic(values, resid, design),
                        **{f"Q{i}Bp": quantiles[i] for i in quantiles.index},
                        SpreadBp=quantiles[5] - quantiles[1],
                    )
                )

        # Joint sorts within each shock direction, conditional on initial strength.
        for name, direction in zip(RESPONSE, ("Up", "Down")):
            subset = day[name].notna() & day[ACTIVITY].notna()
            pair = day.loc[subset, [name, ACTIVITY]]
            if pair.empty:
                continue
            controls_a = x[pair.index, : len(groups["A"])]
            ranks = conditional_ranks(pair.to_numpy(), controls_a)
            buckets = np.ceil(
                3 * pd.DataFrame(ranks, index=pair.index, columns=pair.columns).rank(pct=True)
            )
            for (q, a), stocks in pair.groupby([buckets[name], buckets[ACTIVITY]]):
                cells.append(
                    dict(
                        **key,
                        Direction=direction,
                        ResponseGroup=int(q),
                        ActivityGroup=int(a),
                        Stocks=len(stocks),
                        MeanBp=returns.loc[stocks.index, "1->5"].mean() * 1e4,
                        ResidualBp=residuals.loc[stocks.index, "1->5"].mean() * 1e4,
                    )
                )

    daily = pd.DataFrame(rows)
    daily.to_csv(output / "factor_daily.csv", index=False)
    keys = ["Factor", "Stage"]
    summary = period_means(daily, keys)
    summary.to_csv(output / "factor_summary.csv", index=False)
    by = daily.groupby(["MarketState", *keys])
    by.mean(numeric_only=True).assign(Days=by.size()).to_csv(output / "factor_state.csv")
    pd.DataFrame(correlations).groupby("Factor").mean(numeric_only=True).to_csv(
        output / "correlations.csv"
    )
    if cells:
        period_means(
            pd.DataFrame(cells), ["Direction", "ResponseGroup", "ActivityGroup"]
        ).to_csv(output / "activity_groups.csv", index=False)
    columns = [
        "Factor",
        "Stage",
        "Days",
        "Coverage",
        "HeadCoverage",
        "RankIC",
        "ResidualRankIC",
        "PartialRankIC",
        "SpreadBp",
    ]
    print(
        summary.loc[(summary.Period == "All") & (summary.Stage == "1->5"), columns].to_string(
            index=False, float_format="{:.4f}".format
        )
    )


def period_means(daily, keys):
    """Equal-weight dates within each year and over the full sample."""
    frames = []
    for period in ("All", *daily.Date.str[:4].unique()):
        frame = daily if period == "All" else daily[daily.Date.str.startswith(period)]
        by = frame.groupby(keys, sort=False)
        table = by.mean(numeric_only=True)
        table["Days"] = by.size()
        for col in ["PartialRankIC", "SpreadBp", "ResidualBp", "GainBp", "ResidualGainBp"]:
            if col in frame:
                table[col + "Days"] = by[col].count()
        for col, prefix in [("GainBp", ""), ("ResidualGainBp", "Residual")]:
            if col in frame:
                ci = by[col].apply(lambda s: feature_check.interval(s.to_numpy()))
                table[prefix + "LoBp"] = ci.str[0]
                table[prefix + "HiBp"] = ci.str[1]
        frames.append(table.assign(Period=period).reset_index())
    return pd.concat(frames, ignore_index=True)


def compare_head(day, forecasts):
    """Select each basket from exactly the same PPNet candidates before scoring."""
    head = day[SCORE].nlargest(2 * K).index
    scores = {"PPNet": day[SCORE], **forecasts}
    baskets, levels, gains = {}, {}, []
    key = dict(Date=day.Date.iat[0], MarketState=day.MarketState.iat[0])
    for name, score in scores.items():
        order = score.loc[head].sort_values(ascending=False, kind="stable").index
        baskets[name] = set(order[:K])
        top, following = day.loc[order[:K]], day.loc[order[K:]]
        ret = top.RET_5D
        levels[name] = dict(
            **key,
            Group=name,
            PoolExcessBp=(ret.mean() - day.RET_5D.mean()) * 1e4,
            ResidualBp=top.Residual.mean() * 1e4,
            SpreadBp=(ret.mean() - following.RET_5D.mean()) * 1e4,
            ResidualSpreadBp=(top.Residual.mean() - following.Residual.mean()) * 1e4,
            ShortfallBp=(-0.05 - ret).clip(lower=0).mean() * 1e4,
            LabelCoverage=ret.notna().mean(),
            ResidualCoverage=top.Residual.notna().mean(),
        )
    pairs = [("B", "A"), ("C1", "B"), ("C", "C1"), ("C", "B"), ("D", "C"), ("D", "A")]
    for new, old in pairs + [(name, "PPNet") for name in forecasts]:
        a, b = levels[new], levels[old]
        gains.append(
            dict(
                **key,
                Comparison=f"{new}-{old}",
                GainBp=a["PoolExcessBp"] - b["PoolExcessBp"],
                ResidualGainBp=a["ResidualBp"] - b["ResidualBp"],
                SpreadDeltaBp=a["SpreadBp"] - b["SpreadBp"],
                ShortfallDeltaBp=a["ShortfallBp"] - b["ShortfallBp"],
                Changed=len(baskets[new] - baskets[old]),
            )
        )
    return list(levels.values()), gains


def rolling_check(panel, calendar, x, groups, min_days, output):
    """Fit on mature full-pool residuals and evaluate only the original top 60."""
    y = panel.Residual.to_numpy()
    counts = panel.groupby("Date").Residual.transform("count").to_numpy()
    levels, gains = [], []
    splits = feature_check.monthly_splits(panel, calendar, min_days)
    for month, days, train, test in splits:
        LOGGER.info("Ridge %s: %d mature training dates", month, days)
        weights = len(train) / (days * counts[train])
        predictions = feature_check.forecast("Ridge", x, y, groups, train, test, weights, 1)
        scores = pd.DataFrame(predictions, index=test)
        for _, day in panel.iloc[test].groupby("Date", sort=True):
            baskets, comparisons = compare_head(day, scores.loc[day.index].to_dict("series"))
            levels.extend(baskets)
            gains.extend(comparisons)
    if not gains:
        raise ValueError(
            f"Factor reports saved. Need {min_days} mature signal days and a later test month."
        )
    levels = pd.DataFrame(levels)
    daily = pd.DataFrame(gains)
    levels.to_csv(output / "head_daily.csv", index=False)
    period_means(levels, ["Group"]).to_csv(output / "head_summary.csv", index=False)
    daily.to_csv(output / "gains_daily.csv", index=False)
    summary = period_means(daily, ["Comparison"])
    summary.to_csv(output / "gains.csv", index=False)
    for name, period in (
        ("monthly", daily.Date.str[:7].rename("Month")),
        ("state", daily.MarketState),
    ):
        by = daily.groupby([period, "Comparison"])
        by.mean(numeric_only=True).assign(Days=by.size()).to_csv(output / f"gains_{name}.csv")
    print(f"Top60 OOS {daily.Date.min()} through {daily.Date.max()} | mean differences in bp")
    print(
        "A = controls, B = A + response, C1 = B + leg 1, C = C1 + leg 2, D = C + activity and interactions"
    )
    columns = [
        "Comparison",
        "Days",
        "GainBp",
        "ResidualGainBp",
        "ResidualLoBp",
        "ResidualHiBp",
        "SpreadDeltaBp",
        "ShortfallDeltaBp",
        "Changed",
    ]
    print(
        summary.loc[summary.Period == "All", columns].to_string(
            index=False, float_format="{:.2f}".format
        )
    )
    print(
        "ResidualLoBp/HiBp: exploratory 95% interval using 20-session blocks "
        "(requires 60 paired dates). Positive ShortfallDeltaBp is worse."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("checkpoints/predictions.csv"))
    parser.add_argument("--data", type=Path, default=Path("/mnt/datadisk0/cn_data/"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/shock_diagnostics"))
    parser.add_argument("--min-train-days", type=int, default=120)
    args = parser.parse_args()
    if args.min_train_days < 1:
        parser.error("--min-train-days must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        LOGGER.info("Checking prediction pool and adjusted VWAP labels")
        panel, calendar = signal_check.load_panel(args.data, args.predictions)
        calendar = pd.Index(calendar)
        panel = panel.sort_values(signal_check.KEYS).reset_index(drop=True)
        panel = extract_events(args.data, panel, calendar)
        if not panel[FACTORS].notna().any().all():
            raise ValueError(
                "No usable observations for one or more factors. Check minute data and peer coverage."
            )
        LOGGER.info("Screening shock features on %d signal dates", panel.Date.nunique())
        x, groups, controls = design_matrix(panel)
        screen(panel, x, groups, controls, args.output)
        rolling_check(panel, calendar, x, groups, args.min_train_days, args.output)
    print(f"Reports: {args.output}")


if __name__ == "__main__":
    main()
