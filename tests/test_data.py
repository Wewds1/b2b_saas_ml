from __future__ import annotations

from b2b_saas_ml.constants import INDICATOR_COLUMNS, MODEL_NUMERIC_COLUMNS, RAW_DATA_PATH, TARGET_COLUMN
from b2b_saas_ml.data import add_missingness_indicators, engineer_features, load_raw_data, prepare_base_frame, sample_frame, time_split


def test_prepare_base_frame_adds_expected_columns():
    raw = load_raw_data(RAW_DATA_PATH).head(250)
    frame = prepare_base_frame(raw)

    for column in ["billing_pressure", "support_intensity", "usage_gap", "health_gap", "renewal_pressure", "log_mrr", "log_api_calls"]:
        assert column in frame.columns

    for column in INDICATOR_COLUMNS:
        assert f"{column}_missing" in frame.columns


def test_time_split_keeps_order():
    raw = load_raw_data(RAW_DATA_PATH).head(1000)
    frame = prepare_base_frame(raw)
    split = time_split(frame)

    assert len(split.train) > 0
    assert len(split.valid) > 0
    assert len(split.test) > 0
    assert split.train["snapshot_date"].max() <= split.valid["snapshot_date"].min()


def test_missingness_indicators_reflect_nulls():
    raw = load_raw_data(RAW_DATA_PATH).head(100)
    frame = prepare_base_frame(raw)
    frame.loc[frame.index[:5], MODEL_NUMERIC_COLUMNS[0]] = None
    frame = add_missingness_indicators(frame, [MODEL_NUMERIC_COLUMNS[0]])

    indicator = f"{MODEL_NUMERIC_COLUMNS[0]}_missing"
    assert frame[indicator].iloc[:5].eq(1).all()

