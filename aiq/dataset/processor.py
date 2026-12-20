import abc
from typing import List

import pandas as pd
import numpy as np

from aiq.utils.functional import robust_zscore, zscore, neutralize


def get_group_columns(
    df: pd.DataFrame, group: str = None, exclude_cols: List[str] = []
):
    """
    get a group of columns from multi-index columns DataFrame

    Parameters
    ----------
    df : pd.DataFrame
        with multi of columns.
    group : str
        the name of the feature group, i.e. the first level value of the group index.
    exclude_cols : List[str]
        Regex patterns matched against full column names at the last level.
    """
    if group is None:
        cols = df.columns
    else:
        cols = df.columns[df.columns.get_loc(group)]

    if exclude_cols:
        cols = cols[~cols.get_level_values(-1).str.fullmatch("|".join(exclude_cols))]

    return cols


class Processor(abc.ABC):
    """Base interface for data transformations."""

    def __init__(self, fields_group: str = None):
        self.fields_group = fields_group

    def fit(self, df: pd.DataFrame):
        """Fit processor on training data."""
        return self

    @abc.abstractmethod
    def __call__(self, df: pd.DataFrame):
        """
        process the data
        NOTE: **The processor could change the content of `df` inplace !!!!! **
        User should keep a copy of data outside
        Parameters
        ----------
        df : pd.DataFrame
            The raw_df of handler or result from previous processor.
        """
        raise NotImplementedError

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the processor and transform the same dataset.
        """
        self.fit(df)
        return self(df)


class Dropna(Processor):
    def __call__(self, df):
        return df.dropna(subset=get_group_columns(df, self.fields_group))


class Fillna(Processor):
    """Process NaN values by filling with a constant."""

    def __init__(self, fields_group: str = None, fill_value=0):
        super().__init__(fields_group)
        self.fill_value = fill_value

    def __call__(self, df):
        cols = (
            get_group_columns(df, self.fields_group)
            if self.fields_group
            else df.columns
        )
        if len(cols) > 0:
            df[cols] = df[cols].fillna(self.fill_value)
        return df


class RobustZScoreNorm(Processor):
    """Robust ZScore Normalization

    Use robust statistics for Z-Score normalization:
        mean(x) = median(x)
        std(x) = MAD(x) * 1.4826

    Reference:
        https://en.wikipedia.org/wiki/Median_absolute_deviation.
    """

    def __init__(
        self,
        fields_group=None,
        clip_outlier=True,
        exclude_cols=None,
        include_cols=None,
    ):
        super().__init__(fields_group)
        self.clip_outlier = clip_outlier
        self.exclude_cols = exclude_cols or []
        self.include_cols = include_cols or []

    def fit(self, df: pd.DataFrame = None):
        self.cols = get_group_columns(df, self.fields_group, self.exclude_cols)
        if self.include_cols:
            # Match feature names by regex while preserving their column order.
            self.cols = self.cols[
                self.cols.get_level_values(-1).str.contains("|".join(self.include_cols))
            ]
        if len(self.cols) == 0 or df.empty:
            raise ValueError(
                "RobustZScoreNorm requires selected columns and training samples"
            )
        X = df[self.cols].values
        self.mean_train = np.nanmedian(X, axis=0)
        self.std_train = np.nanmedian(np.abs(X - self.mean_train), axis=0)
        self.std_train += 1e-12
        self.std_train *= 1.4826

    def __call__(self, df):
        X = df[self.cols]
        X -= self.mean_train
        X /= self.std_train
        if self.clip_outlier:
            X = X.clip(-3, 3)
        df[self.cols] = X
        return df


class CSDemean(Processor):
    """Subtract each feature's daily mean over the reference universe."""

    def __init__(self, fields_group: str, include_cols: List[str]):
        super().__init__(fields_group)
        self.include_cols = include_cols

    def __call__(
        self, df: pd.DataFrame, reference_mask=None, transform_mask=None
    ) -> pd.DataFrame:
        cols = get_group_columns(df, self.fields_group)
        cols = cols[cols.get_level_values(-1).isin(self.include_cols)]
        values = df[cols].replace([np.inf, -np.inf], np.nan)
        if transform_mask is not None:
            values = values.where(transform_mask, axis=0)
        reference = values if reference_mask is None else values.loc[reference_mask]
        daily_mean = reference.groupby(level="Date").mean()
        df[cols] = values.sub(daily_mean, level="Date")
        return df


class CSNeutralize(Processor):
    """Factors Neutralization"""

    def __init__(
        self,
        fields_group: str = None,
        industry_col: str = None,
        cap_col: str = None,
        factor_cols: List[str] = [],
    ):
        super().__init__(fields_group)
        self.industry_col = industry_col
        self.cap_col = cap_col
        self.factor_cols = factor_cols

    def __call__(self, df, reference_mask=None):
        df = df.groupby(level="Date", group_keys=False).apply(
            neutralize,
            fields_group=self.fields_group,
            industry_col=self.industry_col,
            cap_col=self.cap_col,
            factor_cols=self.factor_cols,
            reference_mask=reference_mask,
        )
        return df


class CSWinsorize(Processor):
    """Cross Sectional Winsorization: winsorize each variable within each date slice."""

    def __init__(
        self,
        fields_group=None,
        lower_quantile=0.01,
        upper_quantile=0.99,
        exclude_cols=None,
    ):
        """
        Parameters
        ----------
        fields_group: grouping key or pattern to select columns (passed to get_group_columns)
        lower_quantile: lower tail cutoff (e.g. 0.01 for 1%)
        upper_quantile: upper tail cutoff (e.g. 0.99 for 99%)
        """
        super().__init__(fields_group)
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.exclude_cols = exclude_cols or []

    def __call__(
        self, df: pd.DataFrame, reference_mask=None, transform_mask=None
    ) -> pd.DataFrame:
        # Identify numeric columns to winsorize
        cols = get_group_columns(df, self.fields_group, self.exclude_cols)

        def winsorize(group: pd.DataFrame) -> pd.DataFrame:
            reference = (
                group
                if reference_mask is None
                else group.loc[reference_mask.reindex(group.index, fill_value=False)]
            )
            if reference.empty:
                return group
            # Estimate bounds on daily members.
            lower_bounds = reference.quantile(self.lower_quantile)
            upper_bounds = reference.quantile(self.upper_quantile)
            # Clip values to bounds
            return group.clip(lower=lower_bounds, upper=upper_bounds, axis=1)

        # Apply bounds to all trading stocks, including non-member history.
        rows = transform_mask if transform_mask is not None else slice(None)
        df.loc[rows, cols] = (
            df.loc[rows, cols]
            .groupby(level="Date", group_keys=False)
            .apply(winsorize)
            .astype(df.dtypes.loc[cols])
        )
        return df


class CSZScoreNorm(Processor):
    """Cross Sectional ZScore Normalization"""

    def __init__(self, fields_group=None, method="zscore", exclude_cols=None):
        super().__init__(fields_group)
        if method == "zscore":
            self.zscore_func = zscore
        elif method == "robust":
            self.zscore_func = robust_zscore
        else:
            raise NotImplementedError(f"This type of input is not supported")
        self.exclude_cols = exclude_cols or []

    def __call__(self, df):
        cols = get_group_columns(df, self.fields_group, self.exclude_cols)
        df[cols] = (
            df[cols].groupby(level="Date", group_keys=False).apply(self.zscore_func)
        )
        return df


class CSRankNorm(Processor):
    """
    Cross Sectional Rank Normalization.

    This processor ranks values across all stocks for each day and
    then normalizes the ranks to have zero mean and unit variance.
    """

    def __init__(self, fields_group: str = None):
        super().__init__(fields_group)

    def __call__(self, df):
        cols = get_group_columns(df, self.fields_group)

        def normalize_group(group):
            ranks = group.rank(method="average")  # rank from 1
            ranks = (ranks - 1) / (len(ranks) - 1)  # scale to [0,1]
            return (ranks - ranks.mean()) / ranks.std(ddof=0)  # z-score

        for col in cols:
            df[col] = (
                df[col].groupby(level="Date", group_keys=False).apply(normalize_group)
            )

        return df
