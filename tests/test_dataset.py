import numpy as np
import pandas as pd

from aiq.dataset.dataset import CSDataset, TSDataset
from aiq.dataset.loader import DataLoader
from aiq.dataset.processor import CSNeutralize, CSWinsorize, CSZScoreNorm


def test_load_instrument_features_filters_and_sorts_dates(tmp_path):
    daily = tmp_path / "features" / "stock" / "daily"
    daily.mkdir(parents=True)
    days = ["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
    quotes = pd.DataFrame({"Date": days, "Close": [10, 11, 12, 13]})
    quotes.iloc[::-1].to_csv(daily / "S00.csv", index=False)

    result = DataLoader.load_instrument_features(
        str(tmp_path), "S00", start_time=days[1], end_time=days[2]
    )
    pd.testing.assert_frame_equal(
        result.reset_index(drop=True), quotes.iloc[1:3].reset_index(drop=True)
    )


def test_cross_sectional_processors():
    index = pd.MultiIndex.from_product(
        [["2023-01-03"], range(120)], names=["Date", "Instrument"]
    )
    industry = np.repeat([0, 1], 60)
    cap = np.tile([10, 10, 15, 15], 30)
    residual = np.tile([-2, 2], 60)
    factor = 10 * industry + 2 * cap + residual
    factor_col = ("feature", "CS_FACTOR")
    frame = pd.DataFrame(
        {
            ("feature", "IND_CLS_L1"): industry,
            ("feature", "FUND_CAP"): cap,
            factor_col: factor,
        },
        index=index,
        dtype=np.float32,
    )
    # Repeated extrema keep the 1st and 99th percentiles unchanged.
    frame.loc[index[[0, -1]], factor_col] = [-1000, 1000]
    exposures = ["IND_CLS_L1", "FUND_CAP"]
    winsorize = CSWinsorize(fields_group="feature", exclude_cols=exposures)
    neutralize = CSNeutralize(
        fields_group="feature",
        industry_col="IND_CLS_L1",
        cap_col="FUND_CAP",
        factor_cols=["CS_FACTOR"],
    )
    normalize = CSZScoreNorm(fields_group="feature", exclude_cols=exposures)

    clipped = winsorize(frame)
    np.testing.assert_allclose(clipped[factor_col], factor)
    neutral = neutralize(clipped)
    np.testing.assert_allclose(neutral[factor_col], residual)
    normalized = normalize(neutral)
    np.testing.assert_allclose(normalized[factor_col], residual / 2)


def test_cs_dataset_matches_ppnet_samples_features_and_labels(tmp_path):
    days = ["2022-01-03", "2022-01-04", "2022-01-05"]
    stocks = [f"S{i:02d}" for i in range(14)]
    index = pd.MultiIndex.from_product([days, stocks], names=["Date", "Instrument"])
    value = np.tile(np.arange(len(stocks), dtype=np.float32), len(days))
    day = np.repeat(np.arange(len(days)), len(stocks))
    data = pd.DataFrame(
        {
            "CS_PRICE": value,
            "TS_RET": value + 100 * day,
            "CS_VOLUME": value**2,
            "IND_CLS_L1": 1,
            "IND_CLS_L2": 2,
            "MKT_RET": day,
            "FUND_CAP": value,
            "RET_5D": value / 100,
        },
        index=index,
        dtype=np.float32,
    )
    data = data.drop(index=(days[0], "S12"))
    data.loc[(days[1], "S00"), ["IND_CLS_L1", "IND_CLS_L2"]] = [0, np.nan]
    data.loc[(days[1], "S10"), "CS_VOLUME"] = np.nan
    data.loc[(days[1], "S11"), ["CS_PRICE", "RET_5D"]] = [10000, np.nan]
    members = [(days[1], s) for s in stocks[:-1]] + [(days[2], s) for s in stocks[1:]]
    (tmp_path / "universes").mkdir()
    pd.DataFrame(members, columns=index.names).to_csv(
        tmp_path / "universes" / "pool.csv", index=False
    )
    kwargs = dict(
        data=data.assign(Is_suspend=0, Is_st=0),
        segments={"valid": (days[1], days[2])},
        split="valid",
        data_dir=str(tmp_path),
        universe="pool",
        seq_len=2,
        feature_names=list(data.columns[:-1]),
        label_names=["RET_5D"],
    )
    tree = CSDataset(**kwargs)
    ppnet = TSDataset(**kwargs)
    first = ppnet[0]
    np.testing.assert_array_equal(first["stock_industry_ids"][0], [0, -1])
    np.testing.assert_array_equal(first["stock_ts_features"][0, :, 0], [0, 100])
    np.testing.assert_array_equal(first["market_state_features"][0, :, 0], [0, 1])
    assert tree.feature_names == ["CS_PRICE", "CS_VOLUME"]

    # S12 joins before it has two observations; S13 enters with pre-segment history.
    expected_keys = [key for key in members if key != (days[1], "S12")]
    assert set(tree.data.index) == set(expected_keys)
    assert tree.data.loc[(days[1], "S11"), "CS_PRICE"] == 3.0
    assert tree.data.loc[(days[1], "S10"), "CS_VOLUME"] == 0.0

    expected = []
    for batch in ppnet:
        keys = ppnet.data.index[batch["sample_indices"]].swaplevel()
        frame = pd.DataFrame(
            batch["stock_cs_features"], index=keys, columns=tree.feature_names
        )
        frame["RET_5D"] = batch["labels"][:, 0]
        expected.append(frame)
    expected = pd.concat(expected).loc[tree.data.index]
    np.testing.assert_allclose(
        tree.data[tree.feature_names], expected[tree.feature_names], atol=1e-6
    )
    pd.testing.assert_series_equal(
        expected["RET_5D"], data.loc[tree.data.index, "RET_5D"]
    )

    supervised = expected.dropna(subset=["RET_5D"])
    returns = supervised[["RET_5D"]]
    daily = returns.groupby(level="Date")
    expected_y = (returns - daily.transform("mean")) / (
        daily.transform("std", ddof=0) + 1e-8
    )
    x, y = tree.get_training_data()
    np.testing.assert_allclose(x, supervised[tree.feature_names], atol=1e-6)
    np.testing.assert_allclose(y, expected_y, atol=1e-6)
    pd.testing.assert_series_equal(tree.data["RET_5D"], expected["RET_5D"])
