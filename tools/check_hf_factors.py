"""Screen industry-relative intraday factors before the first rolling test month."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from aiq.dataset.loader import DataLoader
from aiq.utils.functional import zscore
from aiq.utils.module import init_instance_by_config

if __package__:
    from .rolling_train import TRAIN_MONTHS, build_month_configs, slice_raw_data
else:
    from rolling_train import TRAIN_MONTHS, build_month_configs, slice_raw_data


FACTORS = ["CS_HF_UP_SHOCK_EXCESS_RET", "CS_HF_DOWN_SHOCK_EXCESS_RET"]
RISK = ["FUND_CAP", "VOL20", "TURN20", "BETA60"]
CONTROLS = [
    *RISK,
    "CS_KMID1",
    "CS_RET_1D",
    "CS_EXCESS_RET5",
    "CS_HF_TAIL_RET",
    "CS_HF_UP_SHOCK_RET",
]


def load_panel(config, data_dir, months):
    calendar = DataLoader.load_calendar(str(data_dir))
    first = pd.Period(config["dataset"]["kwargs"]["segments"]["test"][0], freq="M")
    train, _ = build_month_configs(config, calendar, first)
    handler_config = train["data_handler"]
    params = handler_config["kwargs"]
    if not 1 <= months <= TRAIN_MONTHS or params["label_price"] != "vwap":
        raise ValueError(f"Expected VWAP labels and 1 to {TRAIN_MONTHS} months.")
    # A shorter screen retains the original warm-up and the purged label cutoff.
    warmup = pd.Timestamp(params["fit_start_time"]) - pd.Timestamp(params["start_time"])
    start = (first - months).start_time
    params["start_time"] = (start - warmup).strftime("%Y-%m-%d")
    params["fit_start_time"] = start.strftime("%Y-%m-%d")
    segment = (params["fit_start_time"], params["fit_end_time"])
    print(
        f"Signal dates {segment[0]} to {segment[1]}, quotes through {params['end_time']}"
    )
    handler = init_instance_by_config(handler_config, data_dir=str(data_dir))
    stocks = data_dir / "features" / "stock"
    available = set(handler.instruments)
    for freq in ("daily", "5min"):
        available.intersection_update(p.stem for p in (stocks / freq).glob("*.csv"))
    if not available or len(available) != len(handler.instruments):
        raise SystemExit(
            f"Daily and 5min files cover {len(available)}/{len(handler.instruments)} "
            "historical constituents including warm-up. Cannot screen the full pool."
        )

    seq_len = train["dataset"]["kwargs"]["seq_len"]
    raw = slice_raw_data(handler.fetch_data(), handler.calendar, segment, seq_len)
    table = handler.process_data(raw, mode="train")
    daily = raw["daily"]
    volume = daily.Volume.where(daily.Is_suspend.eq(0) & daily.Volume.gt(0))
    vwap = daily.AMount * 10 / volume * daily.Adj_factor
    entry = vwap.groupby(level="Instrument").shift(-1)
    table["PreEntry"] = entry / (daily.Close * daily.Adj_factor) - 1
    history = table.groupby(level="Instrument").cumcount()
    valid = (
        (history >= seq_len - 1)
        & table.index.swaplevel().isin(handler.instruments_d)
        & table.Is_st.eq(0)
        & table.Is_suspend.eq(0)
    )
    cs = [name for name in handler.feature_names if name.startswith("CS_")]
    if len(cs) != train["model"]["kwargs"]["d_cs_feat"]:
        raise ValueError(f"Unexpected CS feature count: {len(cs)}")
    columns = cs + ["IND_CLS_L1", *RISK, "PreEntry", "RET_5D"]
    return table.loc[valid, columns].loc[segment[0] : segment[1]]


def partial_rank_ic(day, factor):
    """Remove the same industry and ranked controls from both ranks."""
    frame = day[[factor, "RET_5D", "IND_CLS_L1", *CONTROLS]].dropna()
    sectors = pd.get_dummies(frame["IND_CLS_L1"], dtype=float)
    x = np.column_stack([sectors, frame[CONTROLS].rank(pct=True)])
    if len(frame) <= x.shape[1] + 2:
        return np.nan
    y = frame[[factor, "RET_5D"]].rank(pct=True).to_numpy()
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if (residual.std(axis=0) < 1e-10).any():
        return np.nan
    return np.corrcoef(residual.T)[0, 1]


def partial_ic_interval(series):
    """Resample contiguous trading days to retain dependence from overlapping labels."""
    values = series.to_numpy(dtype=float)
    if series.count() < 60:
        return np.nan, np.nan
    rng = np.random.default_rng(42)
    n = len(values)
    starts = rng.integers(n, size=(1000, (n + 19) // 20))
    index = (starts[:, :, None] + np.arange(20)).reshape(1000, -1)[:, :n] % n
    samples = values[index]
    means = np.nanmean(samples[np.isfinite(samples).any(axis=1)], axis=1)
    return np.quantile(means, [0.025, 0.975])


def analyze(panel, top_k):
    rows, correlations = [], []
    cs = panel.columns[panel.columns.str.startswith("CS_")]
    for date, day in panel.groupby(level="Date"):
        # Match CS clipping, but keep missing factors visible before fillna.
        day = day.copy()
        observed = cs[day[cs].notna().any()]
        day.loc[:, observed] = zscore(day[observed].to_numpy(), clip_outlier=True)
        for factor in FACTORS:
            sample = day.loc[day[factor].notna()]
            row = dict(Date=date, Factor=factor, Coverage=len(sample) / len(day))
            rows.append(row)
            if len(sample) < 2 * top_k or sample[factor].nunique() < 2:
                continue
            score = sample[factor]
            row["RankIC"] = score.corr(sample.RET_5D, method="spearman")
            pre_entry = sample.PreEntry.where(sample.RET_5D.notna())
            row["PreEntryIC"] = score.corr(pre_entry, method="spearman")
            row["PartialRankIC"] = partial_rank_ic(sample, factor)
            # Select before dropping missing future returns. Include boundary ties.
            for side, group in (
                ("High", sample.nlargest(top_k, factor, keep="all")),
                ("Low", sample.nsmallest(top_k, factor, keep="all")),
            ):
                row[side + "ExcessBP"] = (group.RET_5D.mean() - day.RET_5D.mean()) * 1e4
                row[side + "LabelCoverage"] = group.RET_5D.notna().mean()
            other = sample[cs.drop(factor)]
            # Rank complete columns together. Missing pairs need their own ranks.
            complete = other.notna().all()
            corr = other.loc[:, complete].rank().corrwith(score.rank())
            partial = other.loc[:, ~complete]
            if not partial.empty:
                valid = partial.nunique() > 1
                pair_corr = partial.loc[:, valid].corrwith(score, method="spearman")
                corr = pd.concat([corr, pair_corr])
            correlations.append(corr.rename((date, factor)))

    daily = pd.DataFrame(rows)
    if not correlations:
        raise ValueError("No daily cross-section with sufficient nonconstant scores.")
    corr = pd.DataFrame(correlations, columns=cs).rename_axis(["Date", "Factor"])
    return daily, corr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cfg_file", type=Path, default=Path("configs/ppnet_rolling.yaml")
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--save_dir", type=Path, default=Path("checkpoints/hf_preflight")
    )
    parser.add_argument("--months", type=int, default=TRAIN_MONTHS)
    args = parser.parse_args()
    config = yaml.safe_load(args.cfg_file.read_text(encoding="utf-8"))
    panel = load_panel(config, args.data_dir, args.months)
    daily, corr = analyze(panel, config["evaluator"]["kwargs"]["top_k"])
    args.save_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.save_dir / "daily.csv", index=False)
    corr.groupby(level="Factor").mean().T.to_csv(args.save_dir / "correlations.csv")
    daily["Year"] = daily.Date.str[:4]
    groups = pd.concat([daily, daily.assign(Year="All")]).groupby(["Factor", "Year"])
    summary = groups.mean(numeric_only=True)
    summary["ICDays"] = groups.RankIC.count()
    summary["PartialICDays"] = groups.PartialRankIC.count()
    summary[["Lower95", "Upper95"]] = [
        partial_ic_interval(group.PartialRankIC) for _, group in groups
    ]
    summary.to_csv(args.save_dir / "summary.csv")
    print(summary.round(4).to_string())
    if summary["PartialICDays"].eq(0).any():
        raise SystemExit("Insufficient data for partial RankIC. Check coverage.")


if __name__ == "__main__":
    main()
