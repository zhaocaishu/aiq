import logging
import numpy as np
import pandas as pd

from aiq.dataset.loader import DataLoader
from aiq.ops import Ref

from .backtester import TopKDropoutBacktester
from .risk import RiskEvaluator


class Evaluator:
    """
    Offline evaluation framework for A-share multi-asset prediction models.
    Delegates backtesting execution to specialized strategy instances inside `backtester`.
    """

    def __init__(
        self,
        data_dir: str,
        start_time: str,
        end_time: str,
        benchmark: str = "000905.SH",
        date_col: str = "Date",
        instrument_col: str = "Instrument",
        up_limit_col: str = "Up_limit",
        down_limit_col: str = "Down_limit",
        pred_col: str = "PRED_RET_5D",
        label_col: str = "RET_5D",
        top_k: int = 30,
        logger: logging.Logger = None,
        risk_analysis: bool = True,
        downside_threshold: float = -0.05,
    ):
        self.data_dir = data_dir
        self.start_time = start_time
        self.end_time = end_time
        self.benchmark = benchmark

        self.date_col = date_col
        self.instrument_col = instrument_col
        self.up_limit_col = up_limit_col
        self.down_limit_col = down_limit_col
        self.pred_col = pred_col
        self.label_col = label_col
        self.top_k = top_k
        if not -1.0 <= downside_threshold <= 0.0:
            raise ValueError("downside_threshold must be between -1 and 0")
        self.downside_threshold = downside_threshold
        self.risk_analysis = risk_analysis
        self.risk_evaluator = RiskEvaluator(
            top_k=top_k,
            date_col=date_col,
            instrument_col=instrument_col,
            pred_col=pred_col,
            label_col=label_col,
        )
        self.risk_results = None
        self.topk_results = None

        self.trading_calendar = DataLoader.load_calendar(
            self.data_dir,
            start_time=start_time,
            end_time=end_time,
        )

        self.logger = logger or logging.getLogger(__name__)

        # 初始化具体的策略驱动器
        self.backtester = TopKDropoutBacktester(
            top_k=self.top_k,
            date_col=self.date_col,
            instrument_col=self.instrument_col,
            up_limit_col=self.up_limit_col,
            down_limit_col=self.down_limit_col,
            score_col=self.pred_col,
            trading_calendar=self.trading_calendar,
            logger=self.logger,
            universe_col="IN_UNIVERSE",
        )

    def _compute_bench_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute benchmark 5D returns."""
        ret_5d = Ref(df["Close"], -5) / Ref(df["Close"], -1) - 1
        data = {
            self.date_col: df[self.date_col],
            self.instrument_col: df[self.instrument_col],
            self.label_col: ret_5d,
        }
        return pd.DataFrame(data)

    def _prepare_dataset(self, pred_df: pd.DataFrame) -> pd.DataFrame:
        """Keep all quotes; a missing signal must not remove a holding's prices."""
        pred_df = pred_df[
            [self.date_col, self.instrument_col, self.pred_col, self.label_col]
        ].copy()
        pred_df[self.date_col] = pd.to_datetime(pred_df[self.date_col]).dt.strftime(
            "%Y-%m-%d"
        )

        key_cols = [self.date_col, self.instrument_col]
        universe = DataLoader.load_instruments(
            self.data_dir, self.benchmark, self.start_time, self.end_time
        )[key_cols].copy()
        universe[self.date_col] = pd.to_datetime(universe[self.date_col]).dt.strftime(
            "%Y-%m-%d"
        )

        # Keep full-period quotes for every potential holding, including dates
        # after it leaves the universe, so it can still be valued and sold.
        instruments = universe[self.instrument_col].unique().tolist()

        # Extra history is used only for trailing risk features. It must not
        # extend the portfolio simulation or change its available quote rows.
        history_start = (
            (pd.Timestamp(self.start_time) - pd.Timedelta(days=180)).strftime(
                "%Y-%m-%d"
            )
            if self.risk_analysis
            else self.start_time
        )
        inst_features = DataLoader.load_instruments_features(
            self.data_dir, sorted(instruments), history_start, self.end_time
        )
        for column in ("Is_suspend", "Is_st"):
            invalid = ~inst_features[column].isin([0, 1])
            if invalid.any():
                date, instrument = inst_features.loc[invalid, key_cols].iloc[0]
                raise ValueError(f"{date} {instrument}: {column} 必须为 0 或 1")

        inst_features[self.date_col] = pd.to_datetime(
            inst_features[self.date_col]
        ).dt.strftime("%Y-%m-%d")
        extended_end_time = (
            pd.to_datetime(self.end_time) + pd.Timedelta(days=20)
        ).strftime("%Y-%m-%d")
        bench_features = DataLoader.load_markets_features(
            self.data_dir, [self.benchmark], history_start, extended_end_time
        )
        if self.risk_analysis:
            risk_calendar = DataLoader.load_calendar(
                self.data_dir, start_time=history_start, end_time=self.end_time
            )
            risk_features = self.risk_evaluator.prepare_features(
                inst_features, bench_features, risk_calendar
            )

        inst_features = inst_features.loc[
            inst_features[self.date_col].between(self.start_time, self.end_time)
        ].copy()
        volume = pd.to_numeric(inst_features["Volume"], errors="coerce").astype(float)
        amount = pd.to_numeric(inst_features["AMount"], errors="coerce").astype(float)
        trading = inst_features["Is_suspend"].eq(0)
        vwap = amount / volume.where(trading & volume.gt(0)) * 10
        invalid = trading & (~np.isfinite(vwap) | vwap.le(0))
        if invalid.any():
            date, instrument = inst_features.loc[invalid, key_cols].iloc[0]
            raise ValueError(f"{date} {instrument}: 成交量或成交额无效，无法计算 VWAP")
        inst_features["VWAP"] = vwap
        inst_features = inst_features[
            [
                self.date_col,
                self.instrument_col,
                self.up_limit_col,
                self.down_limit_col,
                "Close",
                "High",
                "Low",
                "VWAP",
                "Adj_factor",
                "Is_suspend",
                "Is_st",
            ]
        ]

        bench_ret = self._compute_bench_returns(bench_features).rename(
            columns={self.label_col: "BENCH_RET_5D"}
        )[[self.date_col, "BENCH_RET_5D"]]
        bench_ret[self.date_col] = pd.to_datetime(bench_ret[self.date_col]).dt.strftime(
            "%Y-%m-%d"
        )

        # Quotes drive the simulation. Signals and benchmark returns are
        # optional observations, so neither is allowed to truncate the market
        # data. Leave missing signals as NaN; never forward-fill old scores.
        df = inst_features.merge(
            pred_df,
            on=key_cols,
            how="left",
            validate="one_to_one",
        ).merge(
            bench_ret,
            on=self.date_col,
            how="left",
            validate="many_to_one",
        )

        # Check membership when planning and executing purchases. Keep quotes
        # outside the universe for valuing and selling existing holdings.
        df["IN_UNIVERSE"] = pd.MultiIndex.from_frame(df[key_cols]).isin(
            pd.MultiIndex.from_frame(universe[key_cols])
        )
        if self.risk_analysis:
            df = df.merge(risk_features, on=key_cols, how="left", validate="one_to_one")

        return df

    def _compute_daily_ic(self, df: pd.DataFrame) -> pd.Series:
        df = df.loc[
            np.isfinite(df[self.label_col]),
            [self.date_col, self.pred_col, self.label_col],
        ]
        if df.empty:
            return pd.Series(dtype=float, name="RankIC")
        return df.groupby(self.date_col)[[self.pred_col, self.label_col]].apply(
            lambda x: (
                x[self.pred_col].corr(x[self.label_col], method="spearman")
                if x[self.pred_col].nunique() > 1 and x[self.label_col].nunique() > 1
                else np.nan
            )
        )

    def _compute_topk_stats(self, group: pd.DataFrame) -> dict:
        """Select before filtering labels; report statistics on observed labels."""
        k = self.top_k
        ranked_pred = group.sort_values(
            [self.pred_col, self.instrument_col], ascending=[False, True], kind="stable"
        )
        top_pred = ranked_pred.iloc[:k]
        observed = top_pred.loc[np.isfinite(top_pred[self.label_col])]
        reference = group.loc[np.isfinite(group[self.label_col])]
        stats = {
            f"PoolExcessReturn@Top{k}": np.nan,
            f"MeanReturnShortfall@Top{k}": np.nan,
            f"MeanReturnSpread@Top{k}": np.nan,
            f"IndexExcessReturn@Top{k}": np.nan,
            f"MeanReturn@Top{k}": np.nan,
            f"TopHitRate@Top{k}": np.nan,
            f"WorstHitRate@Top{k}": np.nan,
            f"LabelCoverage@Top{k}": (
                len(observed) / len(top_pred) if len(top_pred) > 0 else np.nan
            ),
        }
        if observed.empty:
            return stats

        top_return = observed[self.label_col].mean()
        stats[f"MeanReturn@Top{k}"] = top_return
        # The pool baseline includes only the day's stocks with finite signals.
        stats[f"PoolExcessReturn@Top{k}"] = (
            top_return - reference[self.label_col].mean()
        )
        stats[f"MeanReturnShortfall@Top{k}"] = (
            (self.downside_threshold - observed[self.label_col]).clip(lower=0).mean()
        )
        if len(ranked_pred) >= 2 * k:
            next_returns = ranked_pred[self.label_col].iloc[k : 2 * k]
            stats[f"MeanReturnSpread@Top{k}"] = (
                top_return - next_returns[np.isfinite(next_returns)].mean()
            )

        benchmark_observed = observed.loc[np.isfinite(observed["BENCH_RET_5D"])]
        stats[f"IndexExcessReturn@Top{k}"] = (
            benchmark_observed[self.label_col] - benchmark_observed["BENCH_RET_5D"]
        ).mean()

        # Undersized pools and constant labels cannot distinguish the two tails.
        if len(reference) >= 2 * k and reference[self.label_col].nunique() > 1:
            selected = set(observed[self.instrument_col])
            ranked = reference.sort_values(self.label_col, kind="stable")
            top_true = set(ranked.tail(k)[self.instrument_col])
            bottom_true = set(ranked.head(k)[self.instrument_col])
            stats[f"TopHitRate@Top{k}"] = len(selected & top_true) / len(observed)
            stats[f"WorstHitRate@Top{k}"] = len(selected & bottom_true) / len(observed)
        return stats

    def _compute_quantile_returns(self, group: pd.DataFrame) -> dict:
        """Assign score deciles before filtering labels; never split equal scores."""
        quantiles = np.ceil(group[self.pred_col].rank(method="average", pct=True) * 10)
        labels = group[self.label_col].where(np.isfinite(group[self.label_col]))
        returns = labels.groupby(quantiles).mean()
        stats = {f"Q{i}": returns.get(i, np.nan) for i in range(1, 11)}
        stats["Q10-Q1"] = stats["Q10"] - stats["Q1"]
        return stats

    def _compute_monthly_stats(self, daily_rank_ic: pd.Series) -> pd.DataFrame:
        daily = self.topk_results[
            ["PoolExcessReturn", "MeanReturnSpread", "MeanReturnShortfall"]
        ].copy()
        daily.insert(0, "RankIC", daily_rank_ic)
        if self.risk_results is not None:
            attribution = self.risk_results["attribution"]
            if not attribution.empty and attribution["Residual"].notna().any():
                daily["Residual"] = attribution.set_index(self.date_col)["Residual"]
        months = pd.to_datetime(daily.index).strftime("%Y-%m")
        return daily.groupby(months).mean().rename_axis("Month").reset_index()

    @staticmethod
    def _format_value(value: float, percentage: bool = False) -> str:
        if not np.isfinite(value):
            return "--"
        return f"{value:.2%}" if percentage else f"{value:.4f}"

    def _format_metrics(self, metrics: dict, percentage_metrics: tuple = ()) -> str:
        rows = [
            (name, self._format_value(value, name in percentage_metrics))
            for name, value in metrics.items()
        ]
        return pd.DataFrame(rows, columns=["Metric", "Value"]).to_markdown(
            index=False,
            disable_numparse=True,
            colalign=("left", "right") if rows else None,
        )

    def evaluate(self, pred_df: pd.DataFrame) -> str:
        """Evaluate scores against unnormalized, adjusted forward-return labels."""
        df = self._prepare_dataset(pred_df)

        # Only the current universe participates in signal diagnostics. Keep
        # all quotes, including missing signals, for portfolio valuation.
        # Each metric handles missing labels after determining its membership.
        metric_mask = (
            df["IN_UNIVERSE"]
            & df["Is_suspend"].eq(0)
            & df["Is_st"].eq(0)
            & np.isfinite(df[self.pred_col])
        )
        metric_df = df.loc[metric_mask].copy()
        self.risk_results = (
            self.risk_evaluator.evaluate(metric_df) if self.risk_analysis else None
        )

        self.logger.info(
            "统计评测：总样本 %d，候选样本 %d，有效标签 %d",
            len(df),
            len(metric_df),
            np.isfinite(metric_df[self.label_col]).sum(),
        )

        # 1. Daily RankIC, averaged with equal date weights.
        metric_dates = pd.Index(
            sorted(metric_df[self.date_col].unique()), name=self.date_col
        )
        daily_rank_ic = self._compute_daily_ic(metric_df).reindex(metric_dates)
        rank_ic = daily_rank_ic.mean()
        rank_ic_std = daily_rank_ic.std()
        rank_icir = rank_ic / rank_ic_std if rank_ic_std > 1e-12 else np.nan

        # 2. TopK selection and decile membership must not depend on whether a
        # future label is observable. Missing labels never trigger replacements.
        if metric_df.empty:
            daily_topk_stats = pd.DataFrame(
                columns=list(self._compute_topk_stats(metric_df)),
                index=metric_dates,
                dtype=float,
            )
            daily_quantile_returns = pd.DataFrame(
                columns=[f"Q{i}" for i in range(1, 11)] + ["Q10-Q1"],
                dtype=float,
            )
        else:
            groups = metric_df.groupby(self.date_col, sort=True)
            daily_topk_stats = pd.DataFrame(
                [self._compute_topk_stats(group) for _, group in groups],
                index=metric_dates,
            )
            daily_quantile_returns = pd.DataFrame(
                [self._compute_quantile_returns(group) for _, group in groups]
            )

        daily_topk_stats.columns = daily_topk_stats.columns.str.split("@").str[0]
        self.topk_results = daily_topk_stats
        monthly = self._compute_monthly_stats(daily_rank_ic)
        quantile_returns = pd.DataFrame(
            {
                "MeanReturn": daily_quantile_returns.mean(),
                "Days": daily_quantile_returns.count(),
            }
        )
        quantile_returns.index.name = "Quantile"

        # 3. Portfolio Stats
        portfolio_stats = self.backtester.run(df)

        self.logger.info(f"{'═' * 72}")

        # 4. Keep display formatting separate from the numeric statistics.
        rank_table = self._format_metrics({"RankIC": rank_ic, "RankICIR": rank_icir})
        topk_metrics = (
            "PoolExcessReturn",
            "MeanReturnShortfall",
            "MeanReturnSpread",
            "MeanReturn",
            "TopHitRate",
            "WorstHitRate",
        )
        topk_table = self._format_metrics(
            daily_topk_stats[list(topk_metrics)].mean().to_dict(), topk_metrics
        )
        portfolio_display = {
            name: portfolio_stats.get(name, np.nan)
            for name in (
                "CumRet",
                "AnnRet",
                "MaxDrawdown",
                "Sharpe",
                "AnnVol",
                "AvgTurnover",
            )
        }
        portfolio_table = self._format_metrics(
            portfolio_display,
            percentage_metrics=(
                "CumRet",
                "AnnRet",
                "MaxDrawdown",
                "AnnVol",
                "AvgTurnover",
            ),
        )

        quantile_display = quantile_returns.reset_index()
        quantile_display["MeanReturn"] = quantile_display["MeanReturn"].map(
            lambda value: self._format_value(value, percentage=True)
        )
        quantile_table = quantile_display.to_markdown(
            index=False, disable_numparse=True, colalign=("left", "right", "right")
        )
        for col in monthly.columns[1:]:
            monthly[col] = monthly[col].map(
                lambda value: self._format_value(value, percentage=col != "RankIC")
            )
        monthly_table = monthly.to_markdown(
            index=False,
            disable_numparse=True,
            colalign=(
                ("left",) + ("right",) * (len(monthly.columns) - 1)
                if not monthly.empty
                else None
            ),
        )
        warnings = []
        missing_dates = len(set(self.trading_calendar) - set(metric_dates))
        if missing_dates:
            warnings.append(f"{missing_dates} 个交易日无有效预测，未计入模型统计。")
        coverage = daily_topk_stats["LabelCoverage"]
        incomplete = coverage.lt(1).sum()
        if incomplete:
            warnings.append(
                f"{incomplete} 个交易日的入选股票标签不全，日均覆盖率为 {coverage.mean():.2%}，缺失不补选。"
            )
        notice = "\n\n" + "".join(warnings) if warnings else ""
        sections = [
            "## 模型评测",
            "按信号日评估预测分数。标签收益未扣费、未年化，表中 -- 表示无法计算。",
            f"### Top{self.top_k} 选股表现\n\n{topk_table}{notice}",
            "PoolExcessReturn 相对当日有效预测池。"
            f"MeanReturnShortfall 为入选股票低于 {self.downside_threshold:.2%} 的平均缺口，达标计零。"
            f"MeanReturnSpread 为前 {self.top_k} 名减去紧随其后的 {self.top_k} 只股票的等权收益差。"
            "TopHitRate 和 WorstHitRate 分别为入选且标签可观测的股票中，"
            f"未来收益排在候选池前 {self.top_k} 名和后 {self.top_k} 名的比例。",
            f"### 排序能力\n\n{rank_table}\n\nRankICIR 未年化。",
            f"### 十分组收益\n\n{quantile_table}\n\nQ1 预测分最低，Q10 最高。Days 为有效日期数。",
            f"### 月度选股表现\n\n{monthly_table}",
        ]
        if self.risk_results is not None:
            sections.extend(
                ["### 风险诊断", self.risk_evaluator.format_report(self.risk_results)]
            )
        sections.extend(
            [
                "## 策略回测",
                "基于模拟持仓和成交记录，收益已扣除交易费用。",
                portfolio_table,
            ]
        )
        return "\n\n".join(sections)
