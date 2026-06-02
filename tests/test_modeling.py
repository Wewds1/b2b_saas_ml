from __future__ import annotations

from b2b_saas_ml.constants import RAW_DATA_PATH
from b2b_saas_ml.data import load_raw_data, prepare_base_frame, sample_frame, time_split
from b2b_saas_ml.modeling import build_pipeline


def test_pipeline_fit_and_predict():
    raw = load_raw_data(RAW_DATA_PATH)
    frame = sample_frame(prepare_base_frame(raw), size=1200, seed=7)
    split = time_split(frame)
    pipeline = build_pipeline("simple")
    pipeline.fit(split.train.drop(columns=["churn_next_90d"]), split.train["churn_next_90d"].astype(int))
    proba = pipeline.predict_proba(split.valid.drop(columns=["churn_next_90d"]))[:, 1]

    assert len(proba) == len(split.valid)
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0

