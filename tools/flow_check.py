"""Run from the aiq root. Read only daily data and archived out-of-sample predictions."""

import argparse
import os
import warnings
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ["Date", "Instrument"]
SCORE, Y = "PRED_RET_5D", "RET_5D"
STYLE = ["SIZE", "BETA60", "RESVOL60", "LTURN20", "REV5", "MOM60"]
BASE = [SCORE, *STYLE, "VOL20", "Ret", "Day", "D", "D5", "D1", "D3", "NetVol", "R"]
K = 30
MIN_TRAIN_DAYS = 120


def read_flow(path, names, cal):
    if not path:
        return None
    parts = []
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    for part in pd.read_csv(
        path,
        sep=sep,
        usecols=KEYS + ["F"],
        chunksize=200000,
        dtype={"Date": str},
        na_values=["NULL"],
    ):
        part = part[part.Instrument.isin(names)].copy()
        part["Date"] = pd.to_datetime(part.Date)
        parts.append(part[part.Date.isin(cal)])
    frame = pd.concat(parts)
    if frame.empty or frame.duplicated(KEYS).any():
        raise ValueError(
            "No matching large-order data or duplicate (Date, Instrument) keys."
        )
    frame["F"] = pd.to_numeric(frame.F, errors="raise")
    if frame.F.abs().gt(1.01).any():
        raise ValueError("F must use decimal net large-order share. Check units.")
    return frame.pivot(index="Date", columns="Instrument", values="F").reindex(cal)


def stock_data(q, market, flow):
    active = q.Is_suspend.eq(0)
    cap = q.Circ_mv
    adj = q.Adj_factor.where(active & q.Adj_factor.gt(0))
    close = q.Close.where(q.Close.gt(0)) * adj
    vwap = 10 * q.AMount.where(q.AMount.gt(0)) / q.Volume.where(q.Volume.gt(0)) * adj
    ret = close.pct_change(fill_method=None)
    turn = q.Turnover_rate_f.where(active & q.Turnover_rate_f.ge(0)).rolling(20).mean()
    var = market.rolling(60).var()
    beta = ret.rolling(60).cov(market) / var.where(var.gt(1e-12))
    d = q.Mfd_large_amount_ratio.where(active)
    f = d if flow is None else flow.where(active)
    prev = f.shift(1).rolling(3)
    return pd.DataFrame(
        dict(
            Industry=q.Ind_class_l1,
            SIZE=np.log(cap.where(cap.gt(0))),
            VOL20=ret.rolling(20).std(),
            LTURN20=np.log(turn.where(turn.gt(0))),
            BETA60=beta,
            RESVOL60=np.sqrt((ret.rolling(60).var() - beta**2 * var).clip(lower=0)),
            REV5=1 - close / close.shift(5),
            MOM60=close.shift(5) / close.shift(60) - 1,
            Ret=ret,
            Day=q.Close / q.Open.where(q.Open.gt(0)) - 1,
            D=d,
            D5=d.rolling(5).mean(),
            D1=d.shift(),
            D3=d.shift().rolling(3).mean(),
            NetVol=q.Mfd_inflow_vol_ratio,
            Response=vwap / close.shift() - 1,
            OldP=d.shift().rolling(3).median().clip(lower=0),
            F=f,
            F1=f.shift(),
            F3=prev.mean(),
            P=prev.median().clip(lower=0),
            # Audit fields only. Neither is passed to the ranking models.
            PreEntry=vwap.shift(-1) / close - 1,
            Rebuilt=vwap.shift(-5) / vwap.shift(-1) - 1,
        )
    ).replace([np.inf, -np.inf], np.nan)


def load(data, filename, flow_file):
    scores = pd.read_csv(filename, usecols=KEYS + [SCORE, Y], parse_dates=["Date"])
    scores = scores.replace([np.inf, -np.inf], np.nan).dropna(subset=[SCORE])
    if scores.empty or scores.duplicated(KEYS).any():
        raise ValueError("Empty predictions or duplicate stock/date keys.")
    dates = pd.DatetimeIndex(
        pd.read_csv(
            data / "calendars/trade_days.csv", parse_dates=["Date"]
        ).Date.unique()
    ).sort_values()
    days = pd.DatetimeIndex(scores.Date.unique()).sort_values()
    first, last = dates.get_indexer([days[0], days[-1]])
    if not days.isin(dates).all() or first < 60 or last + 5 >= len(dates):
        raise ValueError(
            "Need trading calendar from 60 sessions before through 5 sessions after signals."
        )
    cal = dates[first - 60 : last + 6].rename("Date")
    members = pd.read_csv(data / "universes/000906.SH.csv", parse_dates=["Date"])
    members = members[members.Date.isin(days)]
    names = set(members.Instrument)
    folder = data / "features/stock/daily"
    missing = {s for s in names if not (folder / (s + ".csv")).is_file()}
    required = sorted(missing.intersection(scores.Instrument))
    if required:
        raise FileNotFoundError(
            f"Missing daily quotes for {len(required)} stocks with predictions, "
            f"e.g. {folder / (required[0] + '.csv')}. Restore the files before ranking."
        )
    unavailable = members.Instrument.isin(missing)
    if missing:
        warnings.warn(
            f"Skipping {len(missing)} unscored members without daily quotes "
            f"on {members.loc[unavailable, 'Date'].nunique()} signal dates "
            f"from industry averages, e.g. {sorted(missing)[:3]}."
        )
        names -= missing
    flow = read_flow(flow_file, names, cal)
    index = pd.read_csv(
        data / "features/index/daily/000906.SH.csv", parse_dates=["Date"]
    )
    market = index.set_index("Date").Close.reindex(cal).pct_change(fill_method=None)
    frames = []
    cols = [
        "Date",
        "Is_suspend",
        "Is_st",
        "List_date",
        "Adj_factor",
        "Close",
        "Open",
        "Volume",
        "AMount",
        "Turnover_rate_f",
        "Circ_mv",
        "Ind_class_l1",
        "Mfd_large_amount_ratio",
        "Mfd_inflow_vol_ratio",
    ]
    for code, part in members.loc[~unavailable].groupby("Instrument"):
        q = (
            pd.read_csv(folder / (code + ".csv"), usecols=cols, parse_dates=["Date"])
            .set_index("Date")
            .reindex(cal)
        )
        listed = q.List_date.dropna()
        if listed.empty:
            raise ValueError(f"No listing date for {code}.")
        since = pd.Timestamp(str(listed.iloc[0]).split(".")[0]) + pd.DateOffset(
            months=3
        )
        valid = (
            cal.isin(part.Date) & (cal >= since) & q.Is_suspend.eq(0) & q.Is_st.eq(0)
        )
        f = None if flow is None else flow.get(code, pd.Series(np.nan, index=cal))
        z = stock_data(q, market, f).loc[valid].copy()
        z["Instrument"] = code
        frames.append(z.reset_index())
    universe = pd.concat(frames, ignore_index=True)
    # Use actual same-day industry peers, never a market fallback.
    group = universe.groupby(["Date", "Industry"]).Response
    count = group.transform("count") - 1
    u = universe.Response
    universe["R"] = u - (group.transform("sum") - u) / count.where(count >= 2)
    universe["Joint"] = universe.P * universe.R
    universe["OldJoint"] = universe.OldP * universe.R
    panel = scores.merge(universe, on=KEYS, how="left", validate="1:1", indicator=True)
    if panel._merge.ne("both").any():
        raise ValueError(
            "Prediction pool differs from dated eligible members. Check data vintage, ST and suspension rules."
        )
    # Count missing members conservatively so missing files cannot inflate coverage.
    pool_size = (
        universe.groupby("Date").size() + unavailable.groupby(members.Date).sum()
    )
    panel["PoolCoverage"] = panel.Date.map(scores.groupby("Date").size() / pool_size)
    if panel.PoolCoverage.min() < 0.9 or panel.groupby("Date").size().min() < 100:
        raise ValueError(
            "Incomplete prediction pool. Supply full daily cross sections, not top picks."
        )
    observed = panel[Y].notna()
    bad = observed & (~np.isclose(panel[Y], panel.Rebuilt, atol=0.0001, rtol=0))
    if not observed.any() or bad.any():
        raise ValueError(
            f"{bad.sum()} labels inconsistent with adjusted VWAP or no labels. Check price, units and calendar."
        )
    return (
        panel.sort_values(["Date", SCORE, "Instrument"], ascending=[True, False, True]),
        dates,
    )


def standardize(a):
    lo, hi = np.quantile(a, [0.01, 0.99], axis=0)
    x = a.clip(lo, hi)
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12)


def within(a, codes):
    sums = np.zeros((codes.max() + 1, a.shape[1]))
    np.add.at(sums, codes, a)
    return a - (sums / np.bincount(codes)[:, None])[codes]


def residuals(day):
    # Ex-post attribution only, with the six style controls used in risk.py.
    out = np.full(len(day), np.nan)
    valid = day[STYLE + ["Industry", Y]].notna().all(axis=1).to_numpy()
    if valid.sum() < 100:
        return out
    codes = pd.factorize(day.Industry[valid])[0]
    styles = np.column_stack([day[k].to_numpy() for k in STYLE])
    z = np.full_like(styles, np.nan)
    for i, col in enumerate(styles.T):
        ok = np.isfinite(col)
        z[ok, i] = standardize(col[ok])
    x = within(z[valid], codes)
    y = within(day[Y].to_numpy()[valid, None], codes).ravel()
    out[valid] = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return out


def selections(original, valid, predictions, size):
    # Reorder complete rows only. Stocks without inputs keep their original positions.
    slots = original[:size].copy()
    positions = np.flatnonzero(valid[:size])
    ranked = positions[np.argsort(-predictions[positions], kind="stable")]
    slots[positions] = ranked
    return slots[:K]


def errors(day, valid, forecasts):
    # Evaluate conditional forecasts on the same within-industry target used at fit time.
    y = day[Y].to_numpy()
    mask = valid & np.isfinite(y)
    if not mask.any():
        return {name: np.full(len(day), np.nan) for name in forecasts}
    codes = pd.factorize(day.Industry.to_numpy()[mask])[0]
    truth = np.full(len(day), np.nan)
    truth[mask] = within(y[mask, None], codes).ravel()
    return {name: ((pred - truth) * 1e4) ** 2 for name, pred in forecasts.items()}


def change(day, old, new, resid):
    def mean(a):
        v = a[np.isfinite(a)]
        return v.mean() if len(v) else np.nan

    def delta(a):
        return 1e4 * (mean(a[new]) - mean(a[old]))

    y = day[Y].to_numpy()
    union = np.union1d(old, new)
    observed = np.isfinite(y[union]).all()
    entry = day.PreEntry.to_numpy()
    return dict(
        GainBp=delta(y),
        UpsideBp=delta(np.maximum(y, 0)),
        LessLossBp=delta(np.minimum(y, 0)),
        ResidualBp=delta(resid),
        ShortfallBp=delta(np.maximum(-0.05 - y, 0)),
        PreEntryBp=delta(entry),
        Changed=len(np.setdiff1d(new, old)),
        FullLabelsPct=100 * float(observed),
        CompleteGainBp=delta(y) if observed else np.nan,
        LabelCoveragePct=100 * np.isfinite(y[union]).mean(),
        ResidualCoveragePct=100 * np.isfinite(resid[union]).mean(),
        EntryCoveragePct=100 * np.isfinite(entry[union]).mean(),
    )


def run(panel, dates, exact):
    # Start the exact test with the old-ratio persistence and interaction already included.
    stages = {"Base": BASE + (["OldP", "OldJoint"] if exact else [])}
    if exact:
        stages["Flow"] = ["F"]
        stages["History"] = ["F1", "F3"]
    stages["Persist"] = ["P"]
    stages["Joint"] = ["Joint"]
    cols = sum(stages.values(), [])
    p = len(cols)
    gram = np.zeros((p, p))
    cov = np.zeros(p)
    trained = 0
    pending = []
    rows, audit = [], []
    last_fit = None
    for date, day in panel.groupby("Date", sort=True):
        day = day.reset_index(drop=True)
        month = date.to_period("M")
        if month != last_fit:
            last_fit = month
            cutoff = dates.searchsorted(month.start_time)
            while pending and pending[0][0] < cutoff:
                _, a, b = pending.pop(0)
                gram += a
                cov += b
                trained += 1
            fits = {}
            j = 0
            if trained >= MIN_TRAIN_DAYS:
                for name, group in stages.items():
                    j += len(group)
                    fits[name] = np.linalg.solve(
                        gram[:j, :j] / trained + 0.01 * np.eye(j), cov[:j] / trained
                    )

        valid = day[cols + ["Industry"]].notna().all(axis=1).to_numpy()
        if valid.sum() < 100:
            raise ValueError(
                f"{date.date()}: fewer than 100 rows with required features. Check coverage and units."
            )
        x = standardize(day.loc[valid, cols].to_numpy(dtype=float))
        industry = day.Industry.to_numpy()[valid]
        if fits:
            # Scores use only today's inputs and coefficients fixed before this month.
            centered = within(x, pd.factorize(industry)[0])
            ranks = np.arange(len(day))
            forecasts = {}
            for name, coef in fits.items():
                pred = np.zeros(len(day))
                pred[valid] = centered[:, : len(coef)] @ coef
                forecasts[name] = pred
            order = {}
            for scope, size in (("Top60", 2 * K), ("Pool", len(day))):
                group = {"PPNet": ranks[:K]}
                for name, pred in forecasts.items():
                    group[name] = selections(ranks, valid, pred, size)
                order[scope] = group
            resid = residuals(day)
            sq_error = errors(day, valid, forecasts)
            for scope, group in order.items():
                prev = list(group)
                pairs = list(zip(prev[1:], prev[:-1])) + [
                    ("Joint", "Base"),
                    ("Joint", "PPNet"),
                ]
                for new, old in pairs:
                    stats = change(day, group[old], group[new], resid)
                    if old in sq_error:
                        end = 2 * K if scope == "Top60" else len(day)
                        reduction = (sq_error[old] - sq_error[new])[:end]
                        obs = np.isfinite(reduction)
                        if obs.any():
                            stats["MseReductionBp2"] = reduction[obs].mean()
                    rows.append(
                        dict(
                            Date=date, Scope=scope, Comparison=new + "-" + old, **stats
                        )
                    )
                if scope == "Top60":
                    for i in range(2 * K):
                        audit.append(
                            dict(
                                Date=date,
                                Instrument=day.at[i, "Instrument"],
                                Rank=i + 1,
                                InputsOK=valid[i],
                                TrainDays=trained,
                                ScoreCoveragePct=100 * day.PoolCoverage.iloc[0],
                                PoolInputsPct=100 * valid.mean(),
                                **{k: int(i in idx) for k, idx in group.items()},
                            )
                        )

        # Store sufficient statistics under their exit date, never under the signal date.
        y = day[Y].to_numpy()[valid]
        ok = np.isfinite(y)
        if ok.sum() >= 100:
            codes = pd.factorize(industry[ok])[0]
            xx = within(x[ok], codes)
            yy = within(y[ok, None], codes).ravel()
            pending.append(
                (dates.get_loc(date) + 5, xx.T @ xx / len(xx), xx.T @ yy / len(xx))
            )
    if not rows:
        raise ValueError(
            "Need at least 120 training dates with matured labels, then a new OOS month."
        )
    return pd.DataFrame(rows), pd.DataFrame(audit)


def interval(a):
    if len(a) < 60 or np.isfinite(a).sum() < 60:
        return [np.nan, np.nan]
    rng = np.random.default_rng(79)
    start = rng.integers(len(a), size=(2000, (len(a) + 19) // 20, 1))
    take = ((start + np.arange(20)) % len(a)).reshape(2000, -1)[:, : len(a)]
    return np.nanquantile(np.nanmean(a[take], axis=1), [0.025, 0.975])


def summarize(daily):
    rows = []
    for (scope, name), g in daily.groupby(["Scope", "Comparison"], sort=False):
        for year, d in [("All", g)] + list(g.groupby(g.Date.dt.year)):
            lo, hi = interval(d.GainBp.to_numpy())
            data = d.drop(columns=["Date", "Scope", "Comparison"]).mean().to_dict()
            rows.append(
                dict(
                    Scope=scope,
                    Comparison=name,
                    Period=year,
                    Days=d.GainBp.count(),
                    LoBp=lo,
                    HiBp=hi,
                    **data,
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("file", nargs="?", type=Path)
    files.add_argument("--predictions", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("flow_report"))
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--flow", type=Path, help="CSV or TSV with Instrument, Date, F (decimal)"
    )
    src.add_argument(
        "--proxy", action="store_true", help="Only old D; cannot test new denominator"
    )
    args = parser.parse_args()
    mode = "old_ratio_proxy" if args.proxy else "net_share"
    out = args.out / mode
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Specify another --out directory.")
    print(
        f"Mode: {mode}. Only out-of-sample PPNet predictions should be supplied.",
        flush=True,
    )
    panel, dates = load(args.data, args.predictions or args.file, args.flow)
    daily, audit = run(panel, dates, not args.proxy)
    if "MseReductionBp2" not in daily:
        raise ValueError("No observable returns during the evaluation period.")
    summary = summarize(daily)
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [("daily", daily), ("summary", summary), ("head", audit)]:
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.7f")
    print(
        "OOS range",
        daily.Date.min().date(),
        daily.Date.max().date(),
        "Top60 inputs %.2f%%" % (100 * audit.InputsOK.mean()),
    )
    cols = [
        "Period",
        "Comparison",
        "Days",
        "GainBp",
        "LoBp",
        "HiBp",
        "UpsideBp",
        "LessLossBp",
        "ResidualBp",
        "MseReductionBp2",
        "ShortfallBp",
        "PreEntryBp",
    ]
    print(summary.loc[summary.Scope == "Top60", cols].round(2).to_string(index=False))
    print("Saved", out)


if __name__ == "__main__":
    main()
