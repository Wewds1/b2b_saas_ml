from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import (
    CHANNEL_MAP,
    CONTRACT_MAP,
    COUNTRY_MAP,
    FEATURE_NUMERIC_COLUMNS,
    INDICATOR_COLUMNS,
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
    PLAN_MAP,
    PRICING_MAP,
    RAW_DATA_PATH,
    SUPPORT_MAP,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class SplitData:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw B2B SaaS CSV from disk."""

    data_path = path or RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {data_path}")
    return pd.read_csv(data_path)


def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().str.replace("_", " ", regex=False)


def _title_case(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.title()


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the raw CSV into a consistent tabular ML frame."""

    frame = df.copy()
    if "snapshot_date" in frame.columns:
        frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="coerce")

    for column in [
        "employee_count",
        "month_on_book",
        "renewal_months_left",
        "seat_commitment",
        "seats_purchased",
        "active_seats",
        "seat_utilization_pct",
        "feature_adoption_pct",
        "weekly_logins",
        "admin_logins",
        "api_calls_30d",
        "integrations_active",
        "support_tickets_90d",
        "escalations_90d",
        "unresolved_tickets",
        "csat_score",
        "nps_score",
        "invoice_delay_days",
        "payment_failures_12m",
        "discount_pct",
        "mrr_usd",
        "arr_usd",
        "annual_contract_value_usd",
        "usage_drop_pct",
        "product_health_score",
        "csm_touchpoints_90d",
        "marketing_engagement_score",
        "expansion_signal",
        TARGET_COLUMN,
        "expansion_next_quarter",
        "renewal_risk_score",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "country" in frame.columns:
        normalized = _normalize_text(frame["country"])
        frame["country"] = normalized.map(COUNTRY_MAP).fillna(_title_case(frame["country"]))

    for column in ["region", "city", "industry", "subindustry", "company_size_band", "employee_band", "customer_segment", "lead_source", "billing_cycle", "cloud_region", "currency", "language"]:
        if column in frame.columns:
            frame[column] = _title_case(frame[column]).fillna("Unknown")

    if "contract_type" in frame.columns:
        frame["contract_type"] = _normalize_text(frame["contract_type"]).map(CONTRACT_MAP).fillna("Monthly")

    if "plan_tier" in frame.columns:
        frame["plan_tier"] = _normalize_text(frame["plan_tier"]).map(PLAN_MAP).fillna("Starter")

    if "pricing_model" in frame.columns:
        frame["pricing_model"] = _normalize_text(frame["pricing_model"]).map(PRICING_MAP).fillna("Per Seat")

    if "acquisition_channel" in frame.columns:
        frame["acquisition_channel"] = _normalize_text(frame["acquisition_channel"]).map(CHANNEL_MAP).fillna("Inbound")

    if "support_tier" in frame.columns:
        frame["support_tier"] = _normalize_text(frame["support_tier"]).map(SUPPORT_MAP).fillna("Standard")

    if "company_name" in frame.columns:
        frame["company_name"] = frame["company_name"].astype("string").str.strip().fillna("Unknown")

    if "snapshot_date" in frame.columns and "account_id" in frame.columns:
        frame = frame.sort_values(["account_id", "snapshot_date"]).reset_index(drop=True)

    return frame


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple, explainable features for the churn model."""

    frame = df.copy()
    frame["billing_pressure"] = frame["invoice_delay_days"].fillna(0) + frame["payment_failures_12m"].fillna(0) * 5
    frame["support_intensity"] = (
        frame["support_tickets_90d"].fillna(0)
        + frame["escalations_90d"].fillna(0) * 2
        + frame["unresolved_tickets"].fillna(0)
    )
    frame["usage_gap"] = 100 - frame["feature_adoption_pct"].fillna(0)
    frame["health_gap"] = 100 - frame["product_health_score"].fillna(0)
    frame["renewal_pressure"] = (12 - frame["renewal_months_left"].fillna(0)).clip(lower=0)
    frame["log_mrr"] = np.log1p(frame["mrr_usd"].fillna(0))
    frame["log_api_calls"] = np.log1p(frame["api_calls_30d"].fillna(0))
    return frame


def add_missingness_indicators(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Add one indicator per numeric input so the model can learn from blanks."""

    frame = df.copy()
    for column in columns or INDICATOR_COLUMNS:
        if column in frame.columns:
            frame[f"{column}_missing"] = frame[column].isna().astype(int)
    return frame


def inject_missingness(
    df: pd.DataFrame,
    mode: str,
    rate: float,
    columns: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject synthetic missingness for the imputation comparison notebook."""

    frame = df.copy()
    rng = np.random.default_rng(seed)
    target_columns = columns or MODEL_NUMERIC_COLUMNS
    n_rows = len(frame)

    if mode == "mcar":
        for column in target_columns:
            if column in frame.columns:
                mask = rng.random(n_rows) < rate
                frame.loc[mask, column] = np.nan
    elif mode == "mnar":
        risk = (
            (100 - frame["product_health_score"].fillna(frame["product_health_score"].median())) / 100
            + frame["support_tickets_90d"].fillna(frame["support_tickets_90d"].median()) / 20
            + frame["payment_failures_12m"].fillna(frame["payment_failures_12m"].median()) / 4
            + frame["usage_gap"].fillna(frame["usage_gap"].median()) / 100
        )
        risk = risk.to_numpy(dtype=float)
        risk = (risk - risk.min()) / (risk.max() - risk.min() + 1e-9)
        for column in target_columns:
            if column in frame.columns:
                column_bias = 0.12 if column in {"csat_score", "nps_score", "product_health_score"} else 0.0
                probs = np.clip(rate * (0.45 + 1.25 * risk + column_bias), 0, 0.9)
                mask = rng.random(n_rows) < probs
                frame.loc[mask, column] = np.nan
    else:
        raise ValueError("mode must be 'mcar' or 'mnar'")

    return frame


def time_split(df: pd.DataFrame, train_ratio: float = 0.70, valid_ratio: float = 0.15) -> SplitData:
    """Split rows by time so evaluation is honest for panel data."""

    if "snapshot_date" not in df.columns:
        raise ValueError("snapshot_date is required for a time split")

    ordered = df.sort_values("snapshot_date").reset_index(drop=True)
    train_cut = ordered["snapshot_date"].quantile(train_ratio)
    valid_cut = ordered["snapshot_date"].quantile(train_ratio + valid_ratio)
    train = ordered[ordered["snapshot_date"] <= train_cut].copy()
    valid = ordered[(ordered["snapshot_date"] > train_cut) & (ordered["snapshot_date"] <= valid_cut)].copy()
    test = ordered[ordered["snapshot_date"] > valid_cut].copy()
    return SplitData(train=train, valid=valid, test=test)


def sample_frame(df: pd.DataFrame, size: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Take a reproducible sample for the teaching notebooks."""

    sample_size = min(size, len(df))
    return df.sample(n=sample_size, random_state=seed).sort_values("snapshot_date").reset_index(drop=True)


def prepare_base_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize, engineer features, and add indicators in one place."""

    frame = standardize_dataframe(df)
    frame = engineer_features(frame)
    frame = add_missingness_indicators(frame, INDICATOR_COLUMNS)
    return frame


def required_model_columns() -> tuple[list[str], list[str]]:
    """Return the model's categorical and numeric columns."""

    return MODEL_CATEGORICAL_COLUMNS.copy(), FEATURE_NUMERIC_COLUMNS.copy()

