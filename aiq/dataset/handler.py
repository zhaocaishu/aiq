from typing import List, Optional, Union
import pickle

import pandas as pd
import numpy as np

from aiq.ops import (
    Greater,
    Less,
    Ref,
    Mean,
    Std,
    Rsquare,
    Resi,
    Slope,
    Max,
    Min,
    Quantile,
    Rank,
    IdxMax,
    IdxMin,
    Corr,
    Log,
    Sum,
    Abs,
    EMA,
)
from aiq.utils.module import init_instance_by_config

from .loader import DataLoader
from .processor import Processor, CSWinsorize, CSNeutralize


class DataHandler:
    def __init__(
        self,
        data_dir: str,
        instruments: Union[str, List[str]],
        start_time: str = "",
        end_time: str = "",
        fit_start_time: str = "",
        fit_end_time: str = "",
        label_price: str = "close",
        processors: List[Processor] = [],
    ):
        self.data_dir = data_dir
        self.instruments_d = None
        if isinstance(instruments, str):
            df = DataLoader.load_instruments(
                self.data_dir, instruments, start_time, end_time
            )
            self.instruments = df["Instrument"].unique().tolist()
            self.instruments_d = set(zip(df["Instrument"], df["Date"]))
        else:
            self.instruments = instruments
        self.calendar = DataLoader.load_calendar(
            self.data_dir,
            start_time=start_time,
            end_time=end_time,
        )
        self.start_time = start_time
        self.end_time = end_time
        self.fit_start_time = fit_start_time
        self.fit_end_time = fit_end_time
        self.label_price = label_price
        self.feature_names = []
        self.label_names = []
        self.processors = [init_instance_by_config(proc) for proc in processors]

    def setup_data(self, mode: str = "train") -> pd.DataFrame:
        raise NotImplementedError

    def load(self, filepath: str):
        with open(filepath, "rb") as f:
            loaded_components = pickle.load(f)
            self.processors = loaded_components["processors"]

    def save(self, filepath: str):
        components_to_save = {"processors": self.processors}
        with open(filepath, "wb") as f:
            pickle.dump(components_to_save, f)
        print(f"Processing components successfully saved to {filepath}")


class Alpha158(DataHandler):
    LABEL_EXIT_OFFSETS = {"RET_5D": 5}

    def __init__(
        self,
        data_dir: str,
        instruments: Union[str, List[str]],
        start_time: str = "",
        end_time: str = "",
        fit_start_time: str = "",
        fit_end_time: str = "",
        label_price: str = "close",
        use_hf_features: bool = False,
        processors: List[Processor] = [],
    ):
        super().__init__(
            data_dir,
            instruments,
            start_time,
            end_time,
            fit_start_time,
            fit_end_time,
            label_price,
            processors,
        )

        self.label_names = list(self.LABEL_EXIT_OFFSETS)
        self.use_hf_features = use_hf_features
        self.hf_feature_names = []

    def _get_calendar_index(self) -> pd.DatetimeIndex:
        """Return a normalized, unique and sorted trading calendar."""
        calendar = self.calendar

        if isinstance(calendar, pd.DataFrame):
            if "Date" not in calendar.columns:
                raise ValueError("Trading calendar DataFrame must contain 'Date'.")
            calendar = calendar["Date"]

        calendar_index = pd.DatetimeIndex(pd.to_datetime(calendar, errors="coerce"))
        calendar_index = calendar_index[~calendar_index.isna()]
        calendar_index = calendar_index.normalize().unique().sort_values()

        if len(calendar_index) == 0:
            raise ValueError("Trading calendar is empty.")

        return calendar_index

    def _align_instrument_to_calendar(
        self,
        df: pd.DataFrame,
        calendar: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Align daily quotes for one instrument to the trading calendar.

        Preserve explicit suspension flags and set ``Is_suspend`` to 1 for
        missing trading days between the first and last quotes. Missing
        field values alone do not indicate a suspension.

        On suspension days, use the last available close for OHLC and
        ``Pre_Close``, set price changes and trading activity to zero, and
        forward-fill adjustment factors, fundamentals, and industry codes.
        """
        if df.empty:
            return df

        instrument = df["Instrument"].iloc[0]
        aligned = df.copy()
        aligned["Date"] = pd.to_datetime(
            aligned["Date"], errors="coerce"
        ).dt.normalize()
        aligned = aligned.dropna(subset=["Date"])
        aligned = (
            aligned.sort_values("Date")
            .drop_duplicates(subset=["Date"], keep="last")
            .set_index("Date")
        )

        if aligned.empty:
            return df.iloc[0:0].copy()

        # Do not create observations before the stock has its first valid quote.
        # The dynamic universe filter is responsible for excluding delisted or
        # otherwise ineligible stocks at the sample endpoint.
        first_date = aligned.index.min()
        end_date = aligned.index.max()
        instrument_calendar = calendar[
            (calendar >= first_date) & (calendar <= end_date)
        ]

        original_dates = aligned.index
        aligned = aligned.reindex(instrument_calendar)
        suspension_mask = ~aligned.index.isin(original_dates)
        if "Is_suspend" in aligned:
            suspension_mask |= (
                aligned["Is_suspend"].eq(1).to_numpy(dtype=bool, na_value=False)
            )

        aligned["Instrument"] = instrument
        aligned["Is_suspend"] = suspension_mask.astype(np.int8)
        if "Is_st" not in aligned:
            aligned["Is_st"] = 0

        # Use the last observable close as the unchanged reference price during
        # suspension. This preserves a fixed market-calendar horizon.
        previous_close = aligned["Close"].mask(suspension_mask).ffill()
        for column in ["Open", "High", "Low", "Close", "Pre_Close"]:
            if column in aligned.columns:
                aligned.loc[suspension_mask, column] = previous_close.loc[
                    suspension_mask
                ]

        # A suspension day has no actual transaction.
        zero_fill_columns = [
            "Change",
            "Pct_Chg",
            "Volume",
            "AMount",
            "Turnover_rate",
            "Turnover_rate_f",
            "Volume_ratio",
        ]
        for column in zero_fill_columns:
            if column in aligned.columns:
                aligned.loc[suspension_mask, column] = 0.0

        # Money flow ratios are undefined without trading.
        for column in ["Mfd_inflow_vol_ratio", "Mfd_large_amount_ratio"]:
            if column in aligned.columns:
                aligned.loc[suspension_mask, column] = np.nan

        # Only use information already known at that time. Backward filling is
        # intentionally avoided to prevent future information leakage.
        forward_fill_columns = [
            "Adj_factor",
            "Pe",
            "Pe_ttm",
            "Pb",
            "Ps",
            "Ps_ttm",
            "Dv_ratio",
            "Dv_ttm",
            "Total_share",
            "Float_share",
            "Free_share",
            "Total_mv",
            "Circ_mv",
            "Ind_class_l1",
            "Ind_class_l2",
            "List_date",
        ]
        existing_forward_fill_columns = [
            column for column in forward_fill_columns if column in aligned.columns
        ]
        if existing_forward_fill_columns:
            forward_filled = aligned[existing_forward_fill_columns].ffill()
            aligned.loc[
                suspension_mask,
                existing_forward_fill_columns,
            ] = forward_filled.loc[
                suspension_mask,
                existing_forward_fill_columns,
            ]

        aligned.index.name = "Date"
        aligned = aligned.reset_index()
        aligned["Date"] = aligned["Date"].dt.strftime("%Y-%m-%d")
        return aligned

    def align_instruments_to_calendar(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align all instruments to the same market trading calendar."""
        if df.empty:
            return df

        required_columns = {"Date", "Instrument", "Close"}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(
                "Missing required columns before calendar alignment: "
                f"{sorted(missing_columns)}"
            )

        calendar = self._get_calendar_index()
        aligned_frames = [
            self._align_instrument_to_calendar(group, calendar)
            for _, group in df.groupby("Instrument", sort=False)
        ]
        aligned_frames = [frame for frame in aligned_frames if not frame.empty]

        if not aligned_frames:
            return pd.DataFrame()

        return (
            pd.concat(aligned_frames, ignore_index=True)
            .sort_values(["Instrument", "Date"])
            .reset_index(drop=True)
        )

    def extract_instrument_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Fundamental data
        ind_class_l1 = df["Ind_class_l1"]
        ind_class_l2 = df["Ind_class_l2"]
        cap = np.log(df["Circ_mv"])
        ep = (1.0 / df["Pe_ttm"].replace(0, np.nan)).fillna(0)
        bp = (1.0 / df["Pb"].replace(0, np.nan)).fillna(0)
        sp = (1.0 / df["Ps_ttm"].replace(0, np.nan)).fillna(0)

        # Volume & amount
        volume = df["Volume"] * 100  # 股
        amount = df["AMount"] * 1000  # 元
        vwap = amount / (volume + 1e-12)
        vwap = vwap.where(df["Is_suspend"] == 0, df["Close"])

        # Adjusted prices
        adj_factor = df["Adj_factor"]
        open = df["Open"] * adj_factor
        close = df["Close"] * adj_factor
        high = df["High"] * adj_factor
        low = df["Low"] * adj_factor
        vwap = vwap * adj_factor

        # Turnover rate
        turn = df["Turnover_rate_f"]

        # Moneyflow
        mfd_inflow_vol_ratio = df["Mfd_inflow_vol_ratio"]
        mfd_large_amount_ratio = df["Mfd_large_amount_ratio"]

        # Daily stock state
        features = [
            ind_class_l1,
            ind_class_l2,
            cap,
            ep,
            bp,
            sp,
            (high - low) / open,
            (close - open) / open,
            (close - open) / ((high - low) + 1e-12),
            (high - Greater(open, close)) / open,
            (high - Greater(open, close)) / ((high - low) + 1e-12),
            (Less(open, close) - low) / open,
            (Less(open, close) - low) / ((high - low) + 1e-12),
            (2 * close - high - low) / open,
            (2 * close - high - low) / ((high - low) + 1e-12),
            Log(close / Ref(close, 1)),
            Log(open / Ref(close, 1)),
            high / close,
            low / close,
            vwap / close,
            amount / Mean(amount, 20),
            turn,
            mfd_inflow_vol_ratio,
            mfd_large_amount_ratio,
        ]
        feature_names = [
            "IND_CLS_L1",
            "IND_CLS_L2",
            "FUND_CAP",
            "FUND_EP",
            "FUND_BP",
            "FUND_SP",
            "CS_KLEN",
            "CS_KMID1",
            "CS_KMID2",
            "CS_KUP1",
            "CS_KUP2",
            "CS_KLOW1",
            "CS_KLOW2",
            "CS_KSFT1",
            "CS_KSFT2",
            "CS_RET_1D",
            "CS_GAP",
            "CS_HIGH0",
            "CS_LOW0",
            "CS_VWAP0",
            "CS_AMT_MA20_RATIO",
            "CS_TURN_RATE",
            "CS_MFD_INFLOW_VOL_RATIO",
            "CS_MFD_LARGE_AMT_RATIO",
        ]

        # Rolling features
        windows = [5, 10, 20, 30, 60]
        include = None
        exclude = ["CS_SUMN", "CS_SUMD", "CS_CNTN", "CS_CNTD", "CS_VSUMN", "CS_VSUMD"]

        def use(x):
            return x not in exclude and (include is None or x in include)

        if use("CS_ROC"):
            # https://www.investopedia.com/terms/r/rateofchange.asp
            # Rate of change, the price change in the past d days, divided by latest close price to remove unit
            for d in windows:
                features.append(Ref(close, d) / close)
                feature_names.append("CS_ROC%d" % d)

        if use("CS_MA"):
            # https://www.investopedia.com/ask/answers/071414/whats-difference-between-moving-average-and-weighted-moving-average.asp
            # Simple Moving Average, the simple moving average in the past d days, divided by latest close price to remove unit
            for d in windows:
                features.append(Mean(close, d) / close)
                feature_names.append("CS_MA%d" % d)

        if use("CS_STD"):
            # The standard diviation of close price for the past d days, divided by latest close price to remove unit
            for d in windows:
                features.append(Std(close, d) / close)
                feature_names.append("CS_STD%d" % d)

        if use("CS_BETA"):
            # The rate of close price change in the past d days, divided by latest close price to remove unit
            # For example, price increase 10 dollar per day in the past d days, then Slope will be 10.
            for d in windows:
                features.append(Slope(close, d) / close)
                feature_names.append("CS_BETA%d" % d)

        if use("CS_RESI"):
            # The redisdual for linear regression for the past d days, represent the trend linearity for past d days.
            for d in windows:
                features.append(Resi(close, d) / close)
                feature_names.append("CS_RESI%d" % d)

        if use("CS_RSQR"):
            # The R-sqaure value of linear regression for the past d days, represent the trend linear
            for d in windows:
                features.append(Rsquare(close, d))
                feature_names.append("CS_RSQR%d" % d)

        if use("CS_MAX"):
            # The max price for past d days, divided by latest close price to remove unit
            for d in windows:
                features.append(Max(high, d) / close)
                feature_names.append("CS_MAX%d" % d)

        if use("CS_MIN"):
            # The low price for past d days, divided by latest close price to remove unit
            for d in windows:
                features.append(Min(low, d) / close)
                feature_names.append("CS_MIN%d" % d)

        if use("CS_QTLU"):
            # The 80% quantile of past d day's close price, divided by latest close price to remove unit
            # Used with MIN and MAX
            for d in windows:
                features.append(Quantile(close, d, 0.8) / close)
                feature_names.append("CS_QTLU%d" % d)

        if use("CS_QTLD"):
            # The 20% quantile of past d day's close price, divided by latest close price to remove unit
            for d in windows:
                features.append(Quantile(close, d, 0.2) / close)
                feature_names.append("CS_QTLD%d" % d)

        if use("CS_RANK"):
            # Get the percentile of current close price in past d day's close price.
            # Represent the current price level comparing to past N days, add additional information to moving average.
            for d in windows:
                features.append(Rank(close, d))
                feature_names.append("CS_RANK%d" % d)

        if use("CS_RSV"):
            # Represent the price position between upper and lower resistent price for past d days.
            for d in windows:
                features.append(
                    (close - Min(low, d)) / (Max(high, d) - Min(low, d) + 1e-12)
                )
                feature_names.append("CS_RSV%d" % d)

        if use("CS_IMAX"):
            # The number of days between current date and previous highest price date.
            # Part of Aroon Indicator https://www.investopedia.com/terms/a/aroon.asp
            # The indicator measures the time between highs and the time between lows over a time period.
            # The idea is that strong uptrends will regularly see new highs, and strong downtrends will regularly see new lows.
            for d in windows:
                features.append(IdxMax(high, d) / d)
                feature_names.append("CS_IMAX%d" % d)

        if use("CS_IMIN"):
            # The number of days between current date and previous lowest price date.
            # Part of Aroon Indicator https://www.investopedia.com/terms/a/aroon.asp
            # The indicator measures the time between highs and the time between lows over a time period.
            # The idea is that strong uptrends will regularly see new highs, and strong downtrends will regularly see new lows.
            for d in windows:
                features.append(IdxMin(low, d) / d)
                feature_names.append("CS_IMIN%d" % d)

        if use("CS_IMXD"):
            # The time period between previous lowest-price date occur after highest price date.
            # Large value suggest downward momemtum.
            for d in windows:
                features.append((IdxMax(high, d) - IdxMin(low, d)) / d)
                feature_names.append("CS_IMXD%d" % d)

        if use("CS_CORR"):
            # The correlation between absolute close price and log scaled trading volume
            for d in windows:
                features.append(Corr(close, Log(volume + 1), d))
                feature_names.append("CS_CORR%d" % d)

        if use("CS_CORD"):
            # The correlation between price change ratio and volume change ratio
            for d in windows:
                features.append(
                    Corr(
                        Log(close / Ref(close, 1)),
                        Log(volume + 1.0) - Ref(Log(volume + 1.0), 1),
                        d,
                    )
                )
                feature_names.append("CS_CORD%d" % d)

        if use("CS_CNTP"):
            # The percentage of days in past d days that price go up.
            for d in windows:
                features.append(Mean(close > Ref(close, 1), d))
                feature_names.append("CS_CNTP%d" % d)

        if use("CS_CNTN"):
            # The percentage of days in past d days that price go down.
            for d in windows:
                features.append(Mean(close < Ref(close, 1), d))
                feature_names.append("CS_CNTN%d" % d)

        if use("CS_CNTD"):
            # The diff between past up day and past down day
            for d in windows:
                features.append(
                    Mean(close > Ref(close, 1), d) - Mean(close < Ref(close, 1), d)
                )
                feature_names.append("CS_CNTD%d" % d)

        if use("CS_SUMP"):
            # The total gain / the absolute total price changed
            # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
            for d in windows:
                features.append(
                    Sum(Greater(close - Ref(close, 1), 0), d)
                    / (Sum(Abs(close - Ref(close, 1)), d) + 1e-12)
                )
                feature_names.append("CS_SUMP%d" % d)

        if use("CS_SUMN"):
            # The total lose / the absolute total price changed
            # Can be derived from SUMP by SUMN = 1 - SUMP
            # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
            for d in windows:
                features.append(
                    Sum(Greater(Ref(close, 1) - close, 0), d)
                    / (Sum(Abs(close - Ref(close, 1)), d) + 1e-12)
                )
                feature_names.append("CS_SUMN%d" % d)

        if use("CS_SUMD"):
            # The diff ratio between total gain and total lose
            # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
            for d in windows:
                features.append(
                    (
                        Sum(Greater(close - Ref(close, 1), 0), d)
                        - Sum(Greater(Ref(close, 1) - close, 0), d)
                    )
                    / (Sum(Abs(close - Ref(close, 1)), d) + 1e-12)
                )
                feature_names.append("CS_SUMD%d" % d)

        if use("CS_VMA"):
            # Simple Volume Moving average: https://www.barchart.com/education/technical-indicators/volume_moving_average
            for d in windows:
                features.append(volume / (Mean(volume, d) + 1e-12))
                feature_names.append("CS_VMA%d" % d)

        if use("CS_VSTD"):
            # The standard deviation for volume in past d days.
            for d in windows:
                features.append(Std(volume, d) / (Mean(volume, d) + 1e-12))
                feature_names.append("CS_VSTD%d" % d)

        if use("CS_WVMA"):
            # The volume weighted price change volatility
            for d in windows:
                features.append(
                    Std(Abs(close / Ref(close, 1) - 1) * volume, d)
                    / (Mean(Abs(close / Ref(close, 1) - 1) * volume, d) + 1e-12)
                )
                feature_names.append("CS_WVMA%d" % d)

        if use("CS_VSUMP"):
            # The total volume increase / the absolute total volume changed
            for d in windows:
                features.append(
                    Sum(Greater(volume - Ref(volume, 1), 0), d)
                    / (Sum(Abs(volume - Ref(volume, 1)), d) + 1e-12)
                )
                feature_names.append("CS_VSUMP%d" % d)

        if use("CS_VSUMN"):
            # The total volume increase / the absolute total volume changed
            for d in windows:
                features.append(
                    Sum(Greater(Ref(volume, 1) - volume, 0), d)
                    / (Sum(Abs(volume - Ref(volume, 1)), d) + 1e-12)
                )
                feature_names.append("CS_VSUMN%d" % d)

        if use("CS_VSUMD"):
            # The diff ratio between total volume increase and total volume decrease
            # RSI indicator for volume
            for d in windows:
                features.append(
                    (
                        Sum(Greater(volume - Ref(volume, 1), 0), d)
                        - Sum(Greater(Ref(volume, 1) - volume, 0), d)
                    )
                    / (Sum(Abs(volume - Ref(volume, 1)), d) + 1e-12)
                )
                feature_names.append("CS_VSUMD%d" % d)

        if use("CS_TURN_MA"):
            for d in windows:
                features.append(EMA(turn, d))
                feature_names.append("CS_TURN_MA%d" % d)

        if use("CS_TURN_STD"):
            for d in windows:
                features.append(Std(turn, d))
                feature_names.append("CS_TURN_STD%d" % d)

        # Return volatility
        returns = close / Ref(close, 1) - 1
        return_std = returns.rolling(20, min_periods=20).std()
        if use("CS_RET_STD"):
            features.append(return_std)
            feature_names.append("CS_RET_STD20")

        if use("CS_RISK_ADJ_RET"):
            # Keep a 0.1% daily volatility floor for near-flat histories.
            features.append(
                (close / Ref(close, 5) - 1) / (return_std.clip(lower=1e-3) * np.sqrt(5))
            )
            feature_names.append("CS_RISK_ADJ_RET5")

        # Daily liquidity: price impact per yuan and average trading capacity.
        if use("CS_AMIHUD"):
            illiquidity = returns.abs() / amount.replace(0, np.nan)
            features.append(
                np.log1p(illiquidity.rolling(20, min_periods=20).mean() * 1e8)
            )
            feature_names.append("CS_AMIHUD20")

        if use("CS_LOG_AMT"):
            features.append(np.log1p(amount.rolling(20, min_periods=20).mean()))
            feature_names.append("CS_LOG_AMT20")

        # Feature names
        self.feature_names = feature_names

        # Concat features
        feature_df = pd.concat(
            [
                df[["Instrument", "Date", "Is_suspend", "Is_st"]],
                pd.concat(
                    [
                        features[i].rename(feature_names[i])
                        for i in range(len(feature_names))
                    ],
                    axis=1,
                ).astype("float32"),
            ],
            axis=1,
        )

        # Retain price changes, trading activity and moneyflow as daily paths.
        for name in [
            "CS_RET_1D",
            "CS_GAP",
            "CS_AMT_MA20_RATIO",
            "CS_TURN_RATE",
            "CS_MFD_INFLOW_VOL_RATIO",
            "CS_MFD_LARGE_AMT_RATIO",
        ]:
            ts_name = "TS_" + name[3:]
            feature_df[ts_name] = feature_df[name]
            self.feature_names.append(ts_name)

        # Summarize raw moneyflow before cross-sectional preprocessing.
        mean_name = "CS_MFD_LARGE_AMT_RATIO_MA5"
        feature_df[mean_name] = (
            mfd_large_amount_ratio.rolling(5, min_periods=5).mean().astype("float32")
        )
        self.feature_names.append(mean_name)

        # 根据List_date过滤上市前3个月的数据
        if "List_date" in df.columns:
            list_date = pd.to_datetime(df["List_date"].iloc[0])
            min_date = list_date + pd.DateOffset(months=3)
            feature_df = feature_df[pd.to_datetime(feature_df["Date"]) >= min_date]

        return feature_df

    def _merge_industry_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        # Use unprocessed returns and the industry classification on each date.
        values = pd.DataFrame(
            {
                f"CS_INDUSTRY_RET{window}": 1.0 / feature_df[f"CS_ROC{window}"] - 1
                for window in [5, 20]
            },
            index=feature_df.index,
        )
        returns_5d = values["CS_INDUSTRY_RET5"]
        values["CS_INDUSTRY_UP_RATIO5"] = (
            (returns_5d > 0).astype(float).where(returns_5d.notna())
        )

        reference_mask = feature_df["Is_suspend"].eq(0)
        if "Is_st" in feature_df:
            reference_mask &= feature_df["Is_st"].eq(0).fillna(False)
        if self.instruments_d is not None:
            universe_mask = pd.MultiIndex.from_frame(
                feature_df[["Instrument", "Date"]]
            ).isin(self.instruments_d)
            reference_mask &= universe_mask
        reference = values.where(reference_mask, axis=0)

        # Exclude the stock itself; require at least two valid industry peers.
        groups = reference.groupby([feature_df["Date"], feature_df["IND_CLS_L1"]])
        peer_count = groups.transform("count") - reference.notna().astype(int)
        industry = (groups.transform("sum") - reference.fillna(0)) / peer_count.where(
            peer_count >= 2
        )

        # Small or missing industries fall back to the same-date universe peers.
        market_groups = reference.groupby(feature_df["Date"])
        market_count = market_groups.transform("count") - reference.notna().astype(int)
        market = (
            market_groups.transform("sum") - reference.fillna(0)
        ) / market_count.where(market_count > 0)
        industry = industry.fillna(market)

        for window in [5, 20]:
            name = f"CS_INDUSTRY_RET{window}"
            industry[f"CS_EXCESS_RET{window}"] = values[name] - industry[name]

        self.feature_names.extend(industry.columns.tolist())
        return pd.concat([feature_df, industry.astype("float32")], axis=1)

    def _aggregate_daily_hf_features(self, group: pd.DataFrame) -> pd.Series:
        # Define feature names
        self.hf_feature_names = [
            "CS_HF_RV",
            "CS_HF_SKEW",
            "CS_HF_KURT",
            "CS_HF_RV_IMB",
            "CS_HF_TAIL_RET",
            "CS_HF_AMIHUD",
            "CS_HF_SIGNED_AMT_IMB",
            "CS_HF_TREND_EFF",
            "CS_HF_TAIL_AMT_RATIO",
            "CS_HF_OPEN_RET",
            "CS_HF_OPEN_AMT_RATIO",
            "CS_HF_UP_VOL_RATIO",
            "CS_HF_DOWN_VOL_RATIO",
            "CS_HF_OPEN_RV_RATIO",
            "CS_HF_TAIL_RV_RATIO",
        ]

        # Aggregate one trading day's 5-minute bars into daily HF features
        returns = group["Ret_5m"].dropna()
        amounts = group["AMount"].dropna()

        # Insufficient intraday observations are discarded to avoid noisy features.
        if len(returns) < 20:
            return pd.Series(np.nan, index=self.hf_feature_names, dtype="float32")

        # Bars use interval-end timestamps: 09:35-10:00 and 14:35-15:00.
        open_group = group[group["Bar_minute"].between(575, 600)]
        tail_group = group[group["Bar_minute"].between(875, 900)]
        open_returns = open_group["Ret_5m"]
        tail_returns = tail_group["Ret_5m"]
        open_complete = len(open_group) == 6 and open_returns.notna().all()
        tail_complete = len(tail_group) == 6 and tail_returns.notna().all()
        day_complete = len(group) == 48 and len(returns) == 48
        illiquidity = np.abs(returns) / amounts.replace(0, np.nan)

        # Align amounts with valid intraday returns before computing direction.
        return_amounts = group.loc[returns.index, "AMount"].fillna(0.0)
        total_return_amount = return_amounts.sum()
        total_amount = group["AMount"].fillna(0.0).sum()
        tail_amount = tail_group["AMount"].fillna(0.0).sum()
        amount_complete = (
            day_complete and group["AMount"].notna().all() and total_amount > 0
        )

        # Compare conditional mean volume with the daily mean, not volume shares.
        return_volumes = group.loc[returns.index, "Volume"]
        mean_volume = return_volumes.mean()
        volume_complete = (
            day_complete and return_volumes.notna().all() and mean_volume > 0
        )
        up_vol_ratio = (
            return_volumes[returns > 0].mean() / mean_volume
            if volume_complete
            else np.nan
        )
        down_vol_ratio = (
            return_volumes[returns < 0].mean() / mean_volume
            if volume_complete
            else np.nan
        )
        squared_returns = returns**2
        realized_variance = squared_returns.sum()
        variance_complete = day_complete and 0 < realized_variance < np.inf
        # Weight each bar's direction by its share of daily realized variance.
        variance_imbalance = (
            (np.sign(returns) * squared_returns).sum() / realized_variance
            if variance_complete
            else np.nan
        )

        features = [
            realized_variance,
            returns.skew(),
            returns.kurtosis(),
            variance_imbalance,
            np.prod(1 + tail_returns) - 1 if tail_complete else np.nan,
            np.log1p(np.mean(illiquidity) * 1e8),
            ((np.sign(returns) * return_amounts).sum() / (total_return_amount + 1e-12)),
            returns.sum() / (returns.abs().sum() + 1e-12),
            tail_amount / total_amount if amount_complete and tail_complete else np.nan,
            np.prod(1 + open_returns) - 1 if open_complete else np.nan,
            (
                open_group["AMount"].sum() / total_amount
                if amount_complete and open_complete
                else np.nan
            ),
            up_vol_ratio,
            down_vol_ratio,
            (
                np.sum(open_returns**2) / realized_variance
                if variance_complete and open_complete
                else np.nan
            ),
            (
                np.sum(tail_returns**2) / realized_variance
                if variance_complete and tail_complete
                else np.nan
            ),
        ]
        return pd.Series(features, index=self.hf_feature_names, dtype="float32")

    def extract_hf_features(
        self,
        hf_df: pd.DataFrame,
        timestamp_col: str = "Trade_time",
    ) -> pd.DataFrame:
        # Extract daily microstructure features from one instrument's intraday bars
        prepared_df = hf_df.copy()
        prepared_df[timestamp_col] = pd.to_datetime(prepared_df[timestamp_col])
        prepared_df["Date"] = prepared_df[timestamp_col].dt.normalize()
        prepared_df["Bar_minute"] = (
            prepared_df[timestamp_col].dt.hour * 60
            + prepared_df[timestamp_col].dt.minute
        )

        # Sorting must precede pct_change so returns remain strictly intraday.
        prepared_df = prepared_df.sort_values(timestamp_col)
        prepared_df["Ret_5m"] = prepared_df.groupby("Date")["Close"].pct_change(
            fill_method=None
        )
        previous_minute = prepared_df.groupby("Date")["Bar_minute"].shift()
        minute = prepared_df["Bar_minute"]
        regular_bar = (
            minute.between(575, 690) | minute.between(785, 900)
        ) & minute.mod(5).eq(0)
        # Bridge the lunch break, but never treat a missing bar as a 5-minute return.
        consecutive = minute.sub(previous_minute).eq(5) | (
            minute.eq(785) & previous_minute.eq(690)
        )
        prepared_df["Ret_5m"] = prepared_df["Ret_5m"].where(regular_bar & consecutive)

        # Include 09:30-09:35 from its own open, without adding an overnight return.
        opening_bar = minute.eq(575) & prepared_df.groupby("Date").cumcount().eq(0)
        prepared_df.loc[opening_bar, "Ret_5m"] = (
            prepared_df.loc[opening_bar, "Close"] / prepared_df.loc[opening_bar, "Open"]
            - 1
        )
        prepared_df["Ret_5m"] = prepared_df["Ret_5m"].astype("float32")

        daily_feature_df = (
            prepared_df.groupby("Date")
            .apply(self._aggregate_daily_hf_features)
            .reset_index()
        )
        daily_feature_df["Instrument"] = prepared_df["Instrument"].iloc[0]

        feature_columns = [
            column
            for column in daily_feature_df.columns
            if column not in ["Date", "Instrument"]
        ]
        return daily_feature_df.dropna(
            how="all",
            subset=feature_columns,
        )

    def _merge_hf_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Load, aggregate and merge HF features for all configured instruments."""
        daily_feature_frames: List[pd.DataFrame] = []

        for instrument in feature_df["Instrument"].unique():
            hf_df = DataLoader.load_instrument_features(
                data_dir=self.data_dir,
                instrument=instrument,
                timestamp_col="Trade_time",
                start_time=self.start_time,
                end_time=self.end_time,
                freq="5min",
            )

            if hf_df is None or hf_df.empty:
                raise ValueError(
                    f"{instrument}: 在 [{self.start_time}, {self.end_time}] "
                    "内缺少5分钟数据"
                )

            daily_feature_df = self.extract_hf_features(
                hf_df,
                timestamp_col="Trade_time",
            )

            if daily_feature_df.empty:
                raise ValueError(f"{instrument}: 分钟数据无法生成有效的日级高频特征")

            daily_feature_frames.append(daily_feature_df)

        hf_feature_df = pd.concat(daily_feature_frames, ignore_index=True)
        hf_feature_df["Date"] = hf_feature_df["Date"].dt.strftime("%Y-%m-%d")

        self.feature_names.extend(
            feature_name
            for feature_name in self.hf_feature_names
            if feature_name not in self.feature_names
        )

        feature_df = pd.merge(
            feature_df,
            hf_feature_df,
            on=["Date", "Instrument"],
            how="left",
        ).sort_values(["Instrument", "Date"])
        feature_df.loc[feature_df["Is_suspend"].eq(1), self.hf_feature_names] = np.nan

        # Track the persistence of intraday direction and tail participation.
        for name in [
            "CS_HF_TAIL_RET",
            "CS_HF_SIGNED_AMT_IMB",
            "CS_HF_TAIL_AMT_RATIO",
        ]:
            ts_name = "TS_" + name[3:]
            feature_df[ts_name] = feature_df[name]
            self.feature_names.append(ts_name)

        # Aggregate raw signals on the aligned calendar before preprocessing.
        for name in ["CS_HF_TAIL_RET", "CS_HF_SIGNED_AMT_IMB"]:
            mean_name = name + "_MA5"
            feature_df[mean_name] = (
                feature_df.groupby("Instrument")[name]
                .transform(lambda values: values.rolling(5, min_periods=5).mean())
                .astype("float32")
            )
            self.feature_names.append(mean_name)

        return feature_df

    def extract_instrument_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values("Date").copy()
        adj_factor = df["Adj_factor"]

        if self.label_price == "close":
            price = df["Close"] * adj_factor

            tradable = df["Is_suspend"].eq(0) & price.notna() & price.gt(0)

        elif self.label_price == "vwap":
            volume = df["Volume"] * 100
            amount = df["AMount"] * 1000

            vwap = amount / volume.replace(0, np.nan)
            price = vwap * adj_factor

            tradable = (
                df["Is_suspend"].eq(0)
                & volume.gt(0)
                & amount.gt(0)
                & price.notna()
                & price.gt(0)
            )
        else:
            raise ValueError("label_price must be one of {'close', 'vwap'}")

        entry = price.shift(-1)
        entry_valid = tradable & tradable.shift(-1, fill_value=False)
        labels = df[["Instrument", "Date"]].copy()
        for name in self.label_names:
            offset = self.LABEL_EXIT_OFFSETS[name]
            valid = entry_valid & tradable.shift(-offset, fill_value=False)
            ret = price.shift(-offset) / entry - 1
            labels[name] = ret.where(valid).astype("float32")
        return labels

    def process(
        self,
        df: pd.DataFrame,
        feature_names: List[str] = [],
        label_names: List[str] = [],
        processors: List[Processor] = [],
        mode: str = "train",
    ) -> pd.DataFrame:
        suspended = df.pop("Is_suspend") if "Is_suspend" in df else None
        is_st = df.pop("Is_st") if "Is_st" in df else None
        column_tuples = [("feature", feature_name) for feature_name in feature_names]
        if label_names:
            column_tuples.extend([("label", label_name) for label_name in label_names])
        df.columns = pd.MultiIndex.from_tuples(column_tuples)

        non_suspended_mask = suspended.eq(0) if suspended is not None else None
        valid_mask = None
        if "Instrument" in df.index.names:
            valid_mask = pd.Series(True, index=df.index)
            if non_suspended_mask is not None:
                valid_mask &= non_suspended_mask.fillna(False)
            if is_st is not None:
                valid_mask &= is_st.eq(0).fillna(False)

        reference_mask = valid_mask
        fit_instruments = None
        if self.instruments_d is not None and valid_mask is not None:
            universe_mask = df.index.swaplevel().isin(self.instruments_d)
            reference_mask = valid_mask & universe_mask
            if mode == "train" and processors:
                # Keep the history of all stocks known by the fit cutoff.
                fit_instruments = {
                    code
                    for code, date in self.instruments_d
                    if date <= self.fit_end_time
                }

        for proc in processors:
            if mode == "train":
                dates = df.index.get_level_values("Date")
                fit_mask = (dates >= self.fit_start_time) & (dates <= self.fit_end_time)
                if fit_instruments is not None:
                    fit_mask &= df.index.isin(fit_instruments, level="Instrument")
                if valid_mask is not None:
                    fit_mask &= valid_mask.reindex(df.index).to_numpy(
                        dtype=bool, na_value=False
                    )
                fit_df = df.loc[fit_mask]
                proc.fit(fit_df)

            # Skip label processing for test mode
            if mode == "test" and proc.fields_group == "label":
                continue

            if isinstance(proc, CSWinsorize):
                df = proc(
                    df,
                    reference_mask=reference_mask,
                    transform_mask=non_suspended_mask,
                )
            elif isinstance(proc, CSNeutralize):
                df = proc(df, reference_mask=reference_mask)
            else:
                df = proc(df)

        df.columns = df.columns.droplevel()
        if suspended is not None:
            df["Is_suspend"] = suspended
        if is_st is not None:
            df["Is_st"] = is_st
        return df

    def fetch_data(self) -> dict:
        """Extract reusable stock factors and labels without fitting processors.

        Industry factors depend on the current handler's universe, so they are
        calculated by ``process_data`` after selecting that handler's window.
        The returned frames must be treated as immutable by callers.
        """
        df = DataLoader.load_instruments_features(
            self.data_dir, self.instruments, self.start_time, self.end_time
        )
        quotes = df[["Date", "Instrument"]].copy()
        quotes["Date"] = pd.to_datetime(quotes["Date"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        quote_index = pd.MultiIndex.from_frame(quotes.dropna()).unique()

        # Align each stock to the common market calendar before calculating any
        # rolling feature or forward label. Missing whole rows are treated as
        # suspension days and filled according to market semantics.
        df = self.align_instruments_to_calendar(df)
        daily = df.set_index(["Date", "Instrument"]).sort_index()
        turnover = daily["Turnover_rate_f"]

        # Extract feature and label from data
        feature_df = df.groupby("Instrument", group_keys=False).apply(
            self.extract_instrument_features
        )
        industry_feature_offset = len(self.feature_names)
        hf = None
        if self.use_hf_features:
            feature_df = self._merge_hf_features(feature_df)
            hf = feature_df.set_index(["Date", "Instrument"])[
                ["CS_HF_TAIL_RET", "CS_HF_SIGNED_AMT_IMB"]
            ].sort_index()
        label_df = df.groupby("Instrument", group_keys=False).apply(
            self.extract_instrument_labels
        )

        feature_label_df = pd.merge(
            feature_df, label_df, on=["Date", "Instrument"], how="inner"
        )
        feature_label_df = feature_label_df.set_index(
            ["Date", "Instrument"]
        ).sort_index()

        return {
            "instrument": feature_label_df,
            "feature_names": list(self.feature_names),
            "label_names": list(self.label_names),
            "industry_feature_offset": industry_feature_offset,
            "quote_index": quote_index,
            "turnover": turnover,
            "daily": daily,
            "hf": hf,
        }

    def _get_quote_bounds(self, quotes: pd.DataFrame) -> pd.DataFrame:
        """Find each stock's actual quotation range within this handler's window."""
        mask = quotes["Instrument"].isin(self.instruments)
        if self.start_time:
            mask &= quotes["Date"] >= pd.Timestamp(self.start_time)
        if self.end_time:
            mask &= quotes["Date"] <= pd.Timestamp(self.end_time)
        return quotes.loc[mask].groupby("Instrument")["Date"].agg(["min", "max"])

    def _select_instrument_window(
        self,
        data: Union[pd.DataFrame, pd.Series],
        quote_bounds: pd.DataFrame,
    ) -> Union[pd.DataFrame, pd.Series]:
        """Copy this window, excluding alignment beyond its actual quotations."""
        dates = pd.to_datetime(data.index.get_level_values("Date"))
        instruments = data.index.get_level_values("Instrument")
        bounds = quote_bounds.reindex(instruments)
        mask = instruments.isin(self.instruments)
        if self.start_time:
            mask &= dates >= pd.Timestamp(self.start_time)
        if self.end_time:
            mask &= dates <= pd.Timestamp(self.end_time)
        mask &= dates >= bounds["min"].to_numpy()
        mask &= dates <= bounds["max"].to_numpy()
        return data.loc[mask].copy(deep=True)

    def _restart_daily_features(
        self,
        feature_df: pd.DataFrame,
        raw_data: dict,
        quote_bounds: pd.DataFrame,
        quotes: pd.DataFrame,
    ) -> pd.DataFrame:
        """Restore daily rolling initialization where a monthly restart matters.

        A stock can resume trading long after the handler's warmup starts. Its
        first 61 observations must then use that first actual monthly quote as
        their origin, rather than suspension rows inherited from the cache.
        """
        daily = raw_data.get("daily")
        if daily is None or feature_df.empty:
            return feature_df

        calendar = self._get_calendar_index()
        cache_start = quotes.groupby("Instrument")["Date"].min()
        output_dates = feature_df.index.to_frame(index=False)
        output_dates["Date"] = pd.to_datetime(output_dates["Date"])
        output_start = output_dates.groupby("Instrument")["Date"].min()
        repair_bounds = quote_bounds.copy()
        positions = calendar.searchsorted(repair_bounds["min"]) + 60
        repair_bounds["max"] = calendar[np.minimum(positions, len(calendar) - 1)]
        affected = repair_bounds["min"].ne(cache_start.reindex(repair_bounds.index))
        affected &= output_start.reindex(repair_bounds.index).le(repair_bounds["max"])
        repair_bounds = repair_bounds.loc[affected]
        if repair_bounds.empty:
            return feature_df

        repair_data = self._select_instrument_window(daily, repair_bounds)
        feature_names = list(self.feature_names)
        try:
            repaired = (
                repair_data.reset_index()
                .groupby("Instrument", group_keys=False)
                .apply(self.extract_instrument_features)
            )
        finally:
            # Extraction normally initializes the feature name list.
            self.feature_names = feature_names
        repaired = repaired.set_index(["Date", "Instrument"])
        overlap = feature_df.index.intersection(repaired.index)
        base_names = raw_data["feature_names"][: raw_data["industry_feature_offset"]]
        feature_df.loc[overlap, base_names] = repaired.loc[overlap, base_names]
        return feature_df

    def _restart_hf_means(
        self,
        feature_df: pd.DataFrame,
        hf: Optional[pd.DataFrame],
        quote_bounds: pd.DataFrame,
    ) -> pd.DataFrame:
        """Restart the first five HF rolling means using the full HF source."""
        # HF aggregation itself is reusable; only the first five rolling means
        # can retain observations preceding the first row in this window.
        # Use the complete HF source, even if prediction factors were sliced to
        # just a short sequence context by the caller.
        if hf is None or hf.empty:
            return feature_df

        hf = self._select_instrument_window(hf, quote_bounds)
        initial = hf.groupby(level="Instrument").head(5)
        overlap = feature_df.index.intersection(initial.index)
        if overlap.empty:
            return feature_df

        for name in ["CS_HF_TAIL_RET", "CS_HF_SIGNED_AMT_IMB"]:
            mean_name = name + "_MA5"
            values = initial.groupby(level="Instrument")[name].transform(
                lambda group: group.rolling(5, min_periods=5).mean()
            )
            feature_df.loc[overlap, mean_name] = values.reindex(overlap).astype(
                "float32"
            )
        return feature_df

    def _restart_turnover_ema(
        self,
        feature_df: pd.DataFrame,
        turnover: pd.Series,
        quote_bounds: pd.DataFrame,
    ) -> pd.DataFrame:
        """Restart EMA at the monthly boundary, before the listing filter."""
        # EMA has an unbounded history, so the complete window is required.
        turnover = self._select_instrument_window(turnover, quote_bounds)
        for window in [5, 10, 20, 30, 60]:
            name = f"CS_TURN_MA{window}"
            if name in feature_df.columns:
                values = turnover.groupby(level="Instrument").transform(
                    lambda group: EMA(group, window)
                )
                feature_df[name] = values.reindex(feature_df.index).astype("float32")
        return feature_df

    def process_data(self, raw_data: dict, mode: str = "train") -> pd.DataFrame:
        """Fit/apply this handler's processors to a private view of raw data."""
        self.feature_names = list(raw_data["feature_names"])

        # A full-period cache may contain trailing suspension rows whose next
        # actual quotation falls after this monthly handler's end date.
        quotes = raw_data["quote_index"].to_frame(index=False)
        quotes["Date"] = pd.to_datetime(quotes["Date"])
        quote_bounds = self._get_quote_bounds(quotes)
        feature_label_df = self._select_instrument_window(
            raw_data["instrument"], quote_bounds
        )
        feature_label_df = self._restart_daily_features(
            feature_label_df, raw_data, quote_bounds, quotes
        )
        feature_label_df = self._restart_hf_means(
            feature_label_df, raw_data.get("hf"), quote_bounds
        )
        feature_label_df = self._restart_turnover_ema(
            feature_label_df, raw_data["turnover"], quote_bounds
        )

        # Industry peers and cross-sectional processor reference masks must
        # always reflect this month's universe, never the cache's union.
        feature_label_df = self._merge_industry_features(feature_label_df.reset_index())
        industry_names = self.feature_names[len(raw_data["feature_names"]) :]
        offset = raw_data["industry_feature_offset"]
        self.feature_names = (
            list(raw_data["feature_names"][:offset])
            + industry_names
            + list(raw_data["feature_names"][offset:])
        )
        feature_label_df = feature_label_df.set_index(["Date", "Instrument"])[
            self.feature_names + self.label_names + ["Is_suspend", "Is_st"]
        ].sort_index()

        # Cached forward returns must not reveal quotations beyond this
        # handler's end date, even when those quotations exist in the cache.
        calendar = self._get_calendar_index()
        dates = pd.to_datetime(feature_label_df.index.get_level_values("Date"))
        for name in self.label_names:
            offset = self.LABEL_EXIT_OFFSETS[name]
            feature_label_df.loc[dates.isin(calendar[-offset:]), name] = np.nan

        return self.process(
            df=feature_label_df,
            feature_names=self.feature_names,
            label_names=self.label_names,
            processors=self.processors,
            mode=mode,
        ).astype("float32")

    def setup_data(self, mode: str = "train") -> pd.DataFrame:
        return self.process_data(self.fetch_data(), mode=mode)


class MarketAlpha158(Alpha158):
    # Market feature layout: 20 dims per index * 3 indices + 3 spreads = 63
    MARKET_WINDOWS = [5, 20, 60]

    IDX_LARGE = "000300.SH"
    IDX_MID = "000905.SH"
    IDX_SMALL = "000852.SH"

    MARKET_REQUIRED_COLUMNS = [
        "Date",
        "Instrument",
        "Close",
        "High",
        "Low",
        "AMount",
        "Turnover_rate_f",
        "Constituent_Number",
        "Constituent_Raise_Number",
        "Constituent_Fall_Number",
        "Constituent_Up_Number",
        "Constituent_Dl_Number",
        "New_High_Num",
        "New_Low_Num",
        "Raise_Num_Ratio",
        "Over250_Avgclose_Num_Ratio",
        "Constituent_Chg_Ratio_M",
    ]

    def __init__(
        self,
        data_dir: str,
        instruments: Union[str, List[str]],
        start_time: str = "",
        end_time: str = "",
        fit_start_time: str = "",
        fit_end_time: str = "",
        market_names: List[str] = [],
        label_price: str = "close",
        use_hf_features: bool = False,
        processors: List[Processor] = [],
        market_processors: List[Processor] = [],
    ):
        super().__init__(
            data_dir,
            instruments,
            start_time,
            end_time,
            fit_start_time,
            fit_end_time,
            label_price,
            use_hf_features,
            processors,
        )

        self.market_names = market_names
        self.market_feature_names = []
        self.market_processors = [
            init_instance_by_config(proc) for proc in market_processors
        ]

    @staticmethod
    def _mkt_prefix(market_name: str) -> str:
        return f"MKT_{market_name.replace('.', '')}_"

    def extract_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract market-state features for a single index (20 dims)."""
        missing = set(self.MARKET_REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Missing market columns: {sorted(missing)}")

        df = df.sort_values("Date")
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        amount = df["AMount"]
        turn_f = df["Turnover_rate_f"]
        number = df["Constituent_Number"].replace(0, np.nan)

        returns = close / Ref(close, 1) - 1
        swing = (high - low) / (Ref(close, 1) + 1e-12)

        features = [returns]
        feature_names = ["RETURN_1D"]

        # Trend & volatility with trimmed windows to reduce collinearity
        for window in self.MARKET_WINDOWS:
            features.extend([Mean(returns, window), Std(returns, window)])
            feature_names.extend([f"RETURN_MEAN_{window}D", f"RETURN_STD_{window}D"])

        # Volatility direction, range-based volatility, trend position
        features.extend(
            [
                Std(returns, 5) / (Std(returns, 60) + 1e-12),
                Mean(swing, 20),
                close / (Max(high, 60) + 1e-12) - 1,
            ]
        )
        feature_names.extend(["VOL_RATIO_5_60", "SWING_MEAN_20D", "DRAWDOWN_60D"])

        # Liquidity
        features.extend(
            [
                amount / (Mean(amount, 5) + 1e-12),
                amount / (Mean(amount, 20) + 1e-12),
                Std(amount, 20) / (Mean(amount, 20) + 1e-12),
                turn_f / (Mean(turn_f, 20) + 1e-12),
            ]
        )
        feature_names.extend(
            ["AMOUNT_REL_5D", "AMOUNT_REL_20D", "AMOUNT_STD_20D", "TURN_REL_20D"]
        )

        # Breadth & sentiment; counts normalized by constituent number
        net_raise = (
            df["Constituent_Raise_Number"] - df["Constituent_Fall_Number"]
        ) / number
        limit_net = (df["Constituent_Up_Number"] - df["Constituent_Dl_Number"]) / number
        nhnl = (df["New_High_Num"] - df["New_Low_Num"]) / number

        features.extend(
            [
                Mean(df["Raise_Num_Ratio"], 5),
                Mean(net_raise, 5),
                Mean(limit_net, 5),
                Mean(nhnl, 20),
                df["Over250_Avgclose_Num_Ratio"],
            ]
        )
        feature_names.extend(
            [
                "RAISE_RATIO_5D",
                "NET_RAISE_5D",
                "LIMIT_NET_5D",
                "NHNL_MEAN_20D",
                "OVER250_RATIO",
            ]
        )

        # Structure: index (weighted) vs median constituent (equal-weight)
        # return divergence; positive = large-cap-driven narrow market
        median_chg = df["Constituent_Chg_Ratio_M"] / 100.0
        features.append(Mean(returns - median_chg, 5))
        feature_names.append("STRUCT_DEV_5D")

        feature_df = pd.concat(
            [
                df[["Date", "Instrument"]],
                pd.concat(
                    [
                        features[i].rename(feature_names[i])
                        for i in range(len(feature_names))
                    ],
                    axis=1,
                ).astype("float32"),
            ],
            axis=1,
        )
        return feature_df.set_index(["Date", "Instrument"]).sort_index()

    def _add_cross_index_spreads(self, market_feature_df: pd.DataFrame) -> pd.DataFrame:
        """Add cross-index style spreads as explicit size-rotation signals."""
        indices = {self.IDX_LARGE, self.IDX_MID, self.IDX_SMALL}
        if not indices.issubset(self.market_names):
            return market_feature_df

        p_l = self._mkt_prefix(self.IDX_LARGE)
        p_m = self._mkt_prefix(self.IDX_MID)
        p_s = self._mkt_prefix(self.IDX_SMALL)

        return market_feature_df.assign(
            MKT_STYLE_RET_ML_20D=(
                market_feature_df[f"{p_m}RETURN_MEAN_20D"]
                - market_feature_df[f"{p_l}RETURN_MEAN_20D"]
            ),
            MKT_STYLE_RET_SM_20D=(
                market_feature_df[f"{p_s}RETURN_MEAN_20D"]
                - market_feature_df[f"{p_m}RETURN_MEAN_20D"]
            ),
            MKT_STYLE_BREADTH_SL_5D=(
                market_feature_df[f"{p_s}RAISE_RATIO_5D"]
                - market_feature_df[f"{p_l}RAISE_RATIO_5D"]
            ),
        )

    def fetch_data(self) -> dict:
        raw_data = super().fetch_data()
        market_df = DataLoader.load_markets_features(
            self.data_dir,
            self.market_names,
            self.start_time,
            self.end_time,
        )

        market_feature_df = pd.concat(
            [
                self.extract_market_features(
                    market_df[market_df["Instrument"] == market_name]
                )
                .add_prefix(self._mkt_prefix(market_name))
                .droplevel("Instrument")
                for market_name in self.market_names
            ],
            axis=1,
            join="inner",
        )

        # Cross-index style spreads (computed before normalization so they
        # go through the same market_processors pipeline)
        market_feature_df = self._add_cross_index_spreads(market_feature_df)

        self.market_feature_names = market_feature_df.columns.tolist()
        raw_data["market"] = market_feature_df
        raw_data["market_feature_names"] = list(self.market_feature_names)
        return raw_data

    def process_data(self, raw_data: dict, mode: str = "train") -> pd.DataFrame:
        feature_label_df = super().process_data(raw_data, mode=mode).reset_index()
        self.market_feature_names = list(raw_data["market_feature_names"])

        # Keep one observation per date when fitting market statistics. Merging
        # first would weight each date by the number of stocks in the universe.
        market_feature_df = raw_data["market"]
        dates = pd.to_datetime(market_feature_df.index.get_level_values("Date"))
        mask = np.ones(len(dates), dtype=bool)
        if self.start_time:
            mask &= dates >= pd.Timestamp(self.start_time)
        if self.end_time:
            mask &= dates <= pd.Timestamp(self.end_time)
        market_feature_df = market_feature_df.loc[mask].copy(deep=True)

        # Process market features (Normalization, etc.)
        market_feature_df = self.process(
            df=market_feature_df,
            feature_names=self.market_feature_names,
            processors=self.market_processors,
            mode=mode,
        ).astype("float32")
        market_feature_df = market_feature_df.reset_index()

        # Merge instrument features with market features
        market_feature_label_df = (
            pd.merge(
                feature_label_df,
                market_feature_df,
                on="Date",
                how="inner",
            )
            .set_index(["Date", "Instrument"])
            .sort_index()
        )

        # Validation
        assert (
            feature_label_df.shape[0] == market_feature_label_df.shape[0]
        ), "Mismatch in row counts after merging."

        self.feature_names.extend(self.market_feature_names)
        return market_feature_label_df

    def load(self, filepath: str):
        with open(filepath, "rb") as f:
            loaded_components = pickle.load(f)
            self.processors = loaded_components["processors"]
            self.market_processors = loaded_components["market_processors"]

    def save(self, filepath: str):
        components_to_save = {
            "processors": self.processors,
            "market_processors": self.market_processors,
        }
        with open(filepath, "wb") as f:
            pickle.dump(components_to_save, f)
        print(f"Processing components successfully saved to {filepath}")
