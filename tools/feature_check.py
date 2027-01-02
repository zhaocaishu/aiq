"""Check whether existing CS and TS inputs add information to rolling PPNet scores.

Use out-of-sample predictions only. Fit the diagnostic models on full-pool
T+1 to T+5 residuals, then evaluate globally and within PPNet's original
top 60. By default the first 120 mature dates are used only for fitting. Gains are
paired changes in equal-weight top-30 returns, before trading costs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

if __package__:
    from . import rolling_train, signal_check
else:
    import signal_check
    import rolling_train

from aiq.utils.module import init_instance_by_config

LOGGER = logging.getLogger("FEATURE_CHECK")
SCORE = signal_check.SCORE
K = signal_check.RISK.top_k
N_CS, N_TS = 174, 12
COMPARISONS = [
    ("B", "A"),
    ("C", "A"),
    ("D", "C"),
    ("D", "C+CS"),
    ("D", "C+TS"),
    ("C", "PPNet"),
    ("D", "PPNet"),
]


def monthly_configs(args, dates, calendar):
    """Prefer the actual monthly configs. Otherwise shift the YAML's warmup."""
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset = config["dataset"]["kwargs"]
    handler = config["data_handler"]["kwargs"]
    old_start = pd.Period(dataset["segments"]["test"][0], "M")
    start, end = dates.min(), dates.max()
    first = pd.Period(start, "M")
    handler["start_time"] = (
        pd.Timestamp(handler["start_time"])
        + pd.DateOffset(months=first.ordinal - old_start.ordinal)
    ).strftime("%Y-%m-%d")
    dataset["segments"]["test"] = [start, end]
    if args.seq_len is not None:
        dataset["seq_len"] = args.seq_len

    windows = []
    for month in pd.period_range(start, end, freq="M"):
        folder = args.rolling_dir / str(month)
        paths = [folder / f"{split}_config.yaml" for split in ("train", "predict")]
        if all(p.is_file() for p in paths):
            train, predict = [
                yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths
            ]
        else:
            if (
                any(p.is_file() for p in paths)
                or (folder / "data_handler.pkl").exists()
            ):
                raise ValueError(f"{month}: incomplete monthly configs in {folder}.")
            train, predict = rolling_train.build_month_configs(config, calendar, month)
        params = predict["dataset"]["kwargs"]
        model = predict["model"]["kwargs"]
        if (model["d_cs_feat"], model["d_ts_feat"]) != (N_CS, N_TS):
            raise ValueError(f"{month}: expected {N_CS} CS and {N_TS} TS features.")
        if args.seq_len is not None and params["seq_len"] != args.seq_len:
            raise ValueError(f"{month}: --seq-len conflicts with the saved config.")
        if params["seq_len"] != train["dataset"]["kwargs"]["seq_len"]:
            raise ValueError(f"{month}: inconsistent train and predict seq_len.")
        fit_end = train["data_handler"]["kwargs"]["fit_end_time"]
        cutoff = calendar.searchsorted(str(month.start_time.date()))
        if cutoff <= 5 or fit_end > calendar[cutoff - 6]:
            raise ValueError(f"{month}: training labels overlap the prediction month.")
        if params["universe"] != signal_check.MARKET or params["label_names"] != [
            "RET_5D"
        ]:
            raise ValueError(f"{month}: expected CSI 800 and RET_5D.")
        windows.append((month, train, predict))

    lengths = {pred["dataset"]["kwargs"]["seq_len"] for _, _, pred in windows}
    if len(lengths) != 1:
        raise ValueError("Cannot pool different TS sequence lengths in one run.")
    LOGGER.info("Rebuilding monthly PPNet inputs with seq_len=%d", lengths.pop())
    return windows


def extract_features(args, panel, calendar):
    """Rebuild the exact test tensors, aligned by date and instrument, not CSV order."""
    windows = monthly_configs(args, panel["Date"], calendar)
    for month, _, _ in windows:
        path = args.rolling_dir / str(month) / "predictions.csv"
        if path.is_file() and path.resolve() != args.predictions.resolve():
            monthly = signal_check.load_predictions(path, ["RET_5D"])
            expected = panel.loc[panel.Date.str.startswith(str(month))].set_index(
                signal_check.KEYS
            )
            actual = monthly.set_index(signal_check.KEYS).reindex(expected.index)
            if not np.allclose(expected[SCORE], actual[SCORE], atol=1e-7, rtol=1e-6):
                raise ValueError(
                    f"{month}: {path} differs from the supplied predictions."
                )
    raw = rolling_train.prepare_raw_data(
        windows[0][1]["data_handler"], windows, args.data, 1234, LOGGER
    )
    keys = pd.MultiIndex.from_frame(panel[["Instrument", "Date"]])
    filled = np.zeros(len(keys), dtype=bool)
    features = None
    for month, train, predict in windows:
        folder = args.rolling_dir / str(month)
        saved = folder / "data_handler.pkl"
        handler = init_instance_by_config(
            predict["data_handler"], data_dir=str(args.data)
        )
        if saved.is_file():
            LOGGER.info("%s: loading %s", month, saved)
            handler.load(str(saved))
        else:
            LOGGER.info("%s: refitting preprocessing only", month)
            fit = init_instance_by_config(
                train["data_handler"], data_dir=str(args.data)
            )
            settings = train["dataset"]["kwargs"]
            subset = rolling_train.slice_raw_data(
                raw, fit.calendar, settings["segments"]["train"], settings["seq_len"]
            )
            fit.process_data(subset, mode="train")
            handler.processors = fit.processors
            handler.market_processors = fit.market_processors
            del fit, subset

        dataset = rolling_train.prepare_dataset(
            handler, raw, predict["dataset"], args.data, split="test"
        )
        cs = [name for name in handler.feature_names if name.startswith("CS_")]
        ts = [name for name in handler.feature_names if name.startswith("TS_")]
        if (len(cs), len(ts)) != (N_CS, N_TS):
            raise ValueError(
                f"{month}: expected 174 CS and 12 TS, got {len(cs)}, {len(ts)}."
            )
        if features is None:
            names = (cs, ts)
            features = np.empty(
                (len(keys), len(cs) + dataset.seq_len * len(ts)), np.float32
            )
        elif names != (cs, ts):
            raise ValueError(f"{month}: feature layout changed.")
        for i in range(len(dataset)):
            batch = dataset[i]
            index = dataset.data.index[batch["sample_indices"]]
            if index[0][1] < panel.Date.iloc[0] or index[0][1] > panel.Date.iloc[-1]:
                continue
            positions = keys.get_indexer(index)
            if (positions < 0).any() or filled[positions].any():
                raise ValueError(
                    f"{month}: dataset and prediction keys differ. Check seq_len and data."
                )
            features[positions, : len(cs)] = batch["stock_cs_features"]
            features[positions, len(cs) :] = batch["stock_ts_features"].reshape(
                len(index), -1
            )
            filled[positions] = True
        del dataset, handler
    if not filled.all():
        raise ValueError(f"Missing PPNet inputs for {keys[~filled][:3].tolist()}.")
    return features


def design_matrix(panel, features):
    """Standardize scores and risk exposures using each signal day's full pool."""
    risk = signal_check.RISK
    styles = panel.groupby("Date")[list(risk.FACTORS)].transform(risk._standardize)
    industry = pd.get_dummies(panel["INDUSTRY"], dummy_na=True, dtype=np.float32)
    score = panel.groupby("Date")[SCORE].transform(
        lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-12)
    )
    n = styles.shape[1] + industry.shape[1]
    x = np.empty((len(panel), n + 1 + features.shape[1]), dtype=np.float32)
    x[:, : styles.shape[1]] = styles.fillna(0)
    x[:, styles.shape[1] : n] = industry
    x[:, n] = score
    x[:, n + 1 :] = features
    if not np.isfinite(x).all():
        raise ValueError("Non-finite diagnostic model inputs.")
    cols = np.arange(x.shape[1])
    groups = {
        "A": cols[:n],
        "B": np.delete(cols, n),
        "C": cols[: n + 1],
        "C+CS": cols[: n + 1 + N_CS],
        "C+TS": np.delete(cols, np.s_[n + 1 : n + 1 + N_CS]),
        "D": cols,
    }
    return x, groups


def monthly_splits(panel, calendar, min_days):
    """Expand the fit sample only when the T+5 exit predates the test month."""
    dates = panel["Date"]
    exits = calendar.take(calendar.get_indexer(dates) + 5)
    observed = panel["Residual"].notna().to_numpy()
    for month, rows in panel.groupby(dates.str[:7], sort=True).indices.items():
        train = np.flatnonzero(observed & (exits < f"{month}-01"))
        days = dates.iloc[train].nunique()
        if days >= min_days:
            yield month, days, train, rows


def forecast(model, x, y, groups, train, test, weights, threads):
    forecasts = {}
    for name, cols in groups.items():
        if model == "Ridge":
            # Minimize the mean squared residual error plus 0.01 * ||coef||².
            regressor = Ridge(alpha=0.01 * len(train), solver="cholesky", copy_X=False)
        else:
            from lightgbm import LGBMRegressor

            regressor = LGBMRegressor(
                n_estimators=60,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=200,
                reg_lambda=1.0,
                max_bin=63,
                random_state=42,
                n_jobs=threads,
                verbosity=-1,
                force_col_wise=True,
            )
        regressor.fit(x[np.ix_(train, cols)], y[train], sample_weight=weights)
        pred = regressor.predict(x[np.ix_(test, cols)])
        if not np.isfinite(pred).all():
            raise ValueError(f"{model} {name}: non-finite predictions.")
        forecasts[name] = pred
    return forecasts


def daily_metrics(day, forecasts, model):
    """Rank before excluding unavailable returns. Keep the same Top60 for all arms."""
    returns = day["RET_5D"].to_numpy() * 1e4
    residual = day["Residual"].to_numpy() * 1e4
    scores = {"PPNet": day[SCORE].to_numpy(), **forecasts}
    levels, gains = [], []
    head = np.argsort(-scores["PPNet"], kind="stable")[: 2 * K]
    # Preserve instrument order when multiple names have the same score.
    for scope, candidates in (("Pool", np.arange(len(day))), ("Top60", np.sort(head))):
        keys = dict(
            Date=day["Date"].iat[0],
            MarketState=day["MarketState"].iat[0],
            Model=model,
            Scope=scope,
        )
        baskets, stats = {}, {}
        ranks = pd.DataFrame(scores, copy=False)
        ranks["Residual"] = residual
        rank_ic = ranks.iloc[candidates].dropna().rank().corr()["Residual"]
        for name, values in scores.items():
            order = np.argsort(-values[candidates], kind="stable")
            selected = candidates[order[:K]]
            baskets[name] = set(selected)
            r = returns[selected]
            e = residual[selected]
            mse = np.nan
            if name != "PPNet":
                error = residual[candidates] - values[candidates] * 1e4
                if np.isfinite(error).any():
                    mse = np.nanmean(error**2)
            stats[name] = dict(
                PoolExcessBp=np.nanmean(r) - np.nanmean(returns)
                if np.isfinite(r).any()
                else np.nan,
                ResidualBp=np.nanmean(e) if np.isfinite(e).any() else np.nan,
                ResidualRankIC=rank_ic[name],
                ShortfallBp=np.nanmean(np.maximum(-500 - r, 0))
                if np.isfinite(r).any()
                else np.nan,
                MseBp2=mse,
                LabelCoverage=np.isfinite(r).mean(),
                ResidualCoverage=np.isfinite(e).mean(),
            )
            levels.append(dict(**keys, Group=name, **stats[name]))

        for new, old in COMPARISONS:
            a, b = stats[new], stats[old]
            gains.append(
                dict(
                    **keys,
                    Comparison=f"{new}-({old})" if "+" in old else f"{new}-{old}",
                    GainBp=a["PoolExcessBp"] - b["PoolExcessBp"],
                    ResidualGainBp=a["ResidualBp"] - b["ResidualBp"],
                    ResidualRankICDelta=a["ResidualRankIC"] - b["ResidualRankIC"],
                    ShortfallDeltaBp=a["ShortfallBp"] - b["ShortfallBp"],
                    MseReductionBp2=b["MseBp2"] - a["MseBp2"],
                    Changed=len(baskets[new] - baskets[old]),
                )
            )
    return levels, gains


def run_models(panel, x, groups, splits, models, threads):
    """Use the same training pool for all arms and equal weight per date."""
    y = panel["Residual"].to_numpy()
    counts = panel.groupby("Date")["Residual"].transform("count").to_numpy()
    levels, gains = [], []
    for month, days, train, test in splits:
        LOGGER.info("%s: %d mature training dates, %d samples", month, days, len(train))
        weights = len(train) / (days * counts[train])
        frame = panel.iloc[test]
        for model in models:
            pred = forecast(model, x, y, groups, train, test, weights, threads)
            for rows in frame.groupby("Date", sort=True).indices.values():
                scores = {name: values[rows] for name, values in pred.items()}
                daily, delta = daily_metrics(frame.iloc[rows], scores, model)
                levels.extend(daily)
                gains.extend(delta)
    return pd.DataFrame(levels), pd.DataFrame(gains)


def interval(values, block=20):
    """Paired circular block bootstrap on signal dates, not individual stocks."""
    n = len(values)
    if np.isfinite(values).sum() < 3 * block:
        return np.nan, np.nan
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(2000, (n + block - 1) // block, 1))
    rows = (starts + np.arange(block)).reshape(2000, -1)[:, :n] % n
    return np.nanquantile(np.nanmean(values[rows], axis=1), [0.025, 0.975])


def summarize(gains):
    results = []
    periods = gains["Date"].str[:4]
    for period in ["All", *sorted(periods.unique())]:
        daily = gains if period == "All" else gains.loc[periods == period]
        for (model, scope, pair), part in daily.groupby(
            ["Model", "Scope", "Comparison"], sort=False
        ):
            part = part.sort_values("Date")
            lo, hi = interval(part.GainBp.to_numpy())
            rlo, rhi = interval(part.ResidualGainBp.to_numpy())
            results.append(
                dict(
                    Period=period,
                    Model=model,
                    Scope=scope,
                    Comparison=pair,
                    Days=part.GainBp.count(),
                    GainBp=part.GainBp.mean(),
                    LoBp=lo,
                    HiBp=hi,
                    ResidualDays=part.ResidualGainBp.count(),
                    ResidualGainBp=part.ResidualGainBp.mean(),
                    ResidualLoBp=rlo,
                    ResidualHiBp=rhi,
                    ResidualRankICDelta=part.ResidualRankICDelta.mean(),
                    ShortfallDeltaBp=part.ShortfallDeltaBp.mean(),
                    MseReductionBp2=part.MseReductionBp2.mean(),
                    Changed=part.Changed.mean(),
                )
            )
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("checkpoints/predictions.csv")
    )
    parser.add_argument("--data", type=Path, default=Path("/mnt/datadisk0/cn_data/"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/diagnostics"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/ppnet_rolling.yaml")
    )
    parser.add_argument(
        "--rolling-dir",
        type=Path,
        help="Trusted monthly artifacts (defaults to the predictions directory).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        choices=[10, 20],
        help="Training window length if monthly configs are absent.",
    )
    parser.add_argument("--min-train-days", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--model", choices=["both", "ridge", "lightgbm"], default="both"
    )
    args = parser.parse_args()
    if min(args.min_train_days, args.threads) < 1:
        parser.error("--min-train-days and --threads must be positive")
    if args.rolling_dir is None:
        args.rolling_dir = args.predictions.parent
    models = {"ridge": "Ridge", "lightgbm": "LightGBM"}
    selected = list(models.values()) if args.model == "both" else [models[args.model]]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOGGER.info("Checking signal horizons using %s", args.predictions)
    with threadpool_limits(limits=1, user_api="blas"):
        panel, calendar = signal_check.load_panel(args.data, args.predictions)
        panel = panel.sort_values(["Date", "Instrument"]).reset_index(drop=True)
        panel["Residual"] = signal_check.run_signal_check(panel, args.output)
        calendar = pd.Index(calendar)
        splits = list(monthly_splits(panel, calendar, args.min_train_days))
        if not splits:
            raise ValueError(
                f"Signal results saved. Need {args.min_train_days} dates with mature "
                "residuals followed by a test month. Check prediction range and risk coverage."
            )
        LOGGER.info(
            "Signal reports saved to %s. Feature evaluation: %s to %s.",
            args.output,
            splits[0][0],
            splits[-1][0],
        )
        features = extract_features(args, panel, calendar)
        x, groups = design_matrix(panel, features)
        del features
        levels, gains = run_models(panel, x, groups, splits, selected, args.threads)

    summary = summarize(gains)
    levels.to_csv(args.output / "feature_daily.csv", index=False)
    gains.to_csv(args.output / "feature_gains_daily.csv", index=False)
    for name, key in (
        ("monthly", gains.Date.str[:7].rename("Month")),
        ("state", gains["MarketState"]),
    ):
        grouped = gains.groupby([key, "Model", "Scope", "Comparison"])
        stats = grouped.mean(numeric_only=True)
        stats["Days"] = grouped.GainBp.count()
        stats["ResidualDays"] = grouped.ResidualGainBp.count()
        stats.to_csv(args.output / f"feature_{name}.csv")
    summary.to_csv(args.output / "feature_gains.csv", index=False)
    print(
        f"OOS {levels.Date.min()} through {levels.Date.max()}, raw label returns in bp."
    )
    print("A=risk, B=A+CS+TS, C=A+PPNet, D=C+CS+TS. Positive shortfall delta is worse.")
    columns = [
        "Model",
        "Scope",
        "Comparison",
        "Days",
        "GainBp",
        "LoBp",
        "HiBp",
        "ResidualGainBp",
        "ResidualRankICDelta",
        "ShortfallDeltaBp",
        "Changed",
    ]
    print(summary.loc[summary.Period == "All", columns].round(4).to_string(index=False))
    print(f"Reports: {args.output}")


if __name__ == "__main__":
    main()
