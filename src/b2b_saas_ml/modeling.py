from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import ARTIFACT_DIR, FEATURE_NUMERIC_COLUMNS, MODEL_CATEGORICAL_COLUMNS, MODEL_NUMERIC_COLUMNS, TARGET_COLUMN
from .data import add_missingness_indicators, engineer_features, prepare_base_frame, standardize_dataframe, time_split


ImputerName = Literal["simple", "knn", "iterative"]


@dataclass(frozen=True)
class TrainingMetrics:
    strategy: str
    valid_auc: float
    test_auc: float
    train_rows: int
    valid_rows: int
    test_rows: int


class B2BFeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn raw rows into the explainable feature frame used by the model."""

    def fit(self, X, y=None):  # noqa: D401
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        frame = standardize_dataframe(frame)
        frame = engineer_features(frame)
        frame = add_missingness_indicators(frame)
        return frame


def _numeric_imputer(strategy: ImputerName):
    if strategy == "simple":
        return SimpleImputer(strategy="median")
    if strategy == "knn":
        return KNNImputer(n_neighbors=7, weights="distance")
    if strategy == "iterative":
        return IterativeImputer(random_state=42, max_iter=12, initial_strategy="median")
    raise ValueError(f"Unsupported imputation strategy: {strategy}")


def build_pipeline(strategy: ImputerName = "simple") -> Pipeline:
    """Build the full training/prediction pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", _numeric_imputer(strategy)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, MODEL_NUMERIC_COLUMNS + [f"{column}_missing" for column in MODEL_NUMERIC_COLUMNS] + [
                "billing_pressure",
                "support_intensity",
                "usage_gap",
                "health_gap",
                "renewal_pressure",
                "log_mrr",
                "log_api_calls",
            ]),
            ("categorical", categorical_pipeline, MODEL_CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = LogisticRegression(max_iter=1200, class_weight="balanced")
    return Pipeline(
        steps=[
            ("features", B2BFeatureBuilder()),
            ("preprocess", preprocessor),
            ("model", classifier),
        ]
    )


def fit_pipeline(train_df: pd.DataFrame, strategy: ImputerName = "simple") -> Pipeline:
    """Fit the end-to-end model pipeline."""

    X_train = train_df.drop(columns=[TARGET_COLUMN], errors="ignore")
    y_train = train_df[TARGET_COLUMN].astype(int)
    pipeline = build_pipeline(strategy)
    pipeline.fit(X_train, y_train)
    return pipeline


def score_pipeline(pipeline: Pipeline, frame: pd.DataFrame) -> float:
    """Compute ROC-AUC for a fitted pipeline."""

    X = frame.drop(columns=[TARGET_COLUMN], errors="ignore")
    y = frame[TARGET_COLUMN].astype(int)
    proba = pipeline.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, proba))


def compare_imputation_strategies(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, TrainingMetrics]:
    """Evaluate the three imputation strategies on the same split."""

    results: dict[str, TrainingMetrics] = {}
    for strategy in ("simple", "knn", "iterative"):
        pipeline = fit_pipeline(train_df, strategy=strategy)  # noqa: S112
        valid_auc = score_pipeline(pipeline, valid_df)
        test_auc = score_pipeline(pipeline, test_df)
        results[strategy] = TrainingMetrics(
            strategy=strategy,
            valid_auc=valid_auc,
            test_auc=test_auc,
            train_rows=len(train_df),
            valid_rows=len(valid_df),
            test_rows=len(test_df),
        )
    return results


def select_best_strategy(results: dict[str, TrainingMetrics]) -> str:
    """Pick the imputer with the highest validation AUC."""

    return max(results.values(), key=lambda item: item.valid_auc).strategy


def train_final_model(frame: pd.DataFrame, strategy: ImputerName = "simple") -> tuple[Pipeline, dict[str, float]]:
    """Train the deployment model and evaluate it on the holdout set."""

    split = time_split(frame)
    train_plus_valid = pd.concat([split.train, split.valid], axis=0).reset_index(drop=True)
    validation_pipeline = fit_pipeline(split.train, strategy=strategy)
    valid_auc = score_pipeline(validation_pipeline, split.valid)
    pipeline = fit_pipeline(train_plus_valid, strategy=strategy)
    test_auc = score_pipeline(pipeline, split.test)
    metrics = {
        "strategy": strategy,
        "valid_auc": valid_auc,
        "test_auc": test_auc,
        "train_rows": float(len(train_plus_valid)),
        "test_rows": float(len(split.test)),
    }
    return pipeline, metrics


def save_model(pipeline: Pipeline, metadata: dict, path: Path | None = None) -> Path:
    """Persist the trained pipeline and a small JSON sidecar."""

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = path or (ARTIFACT_DIR / "churn_model.joblib")
    joblib.dump(pipeline, model_path)
    meta_path = model_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def load_model(path: Path | None = None) -> Pipeline | None:
    """Load the trained pipeline if one exists."""

    model_path = path or (ARTIFACT_DIR / "churn_model.joblib")
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_probability(pipeline: Pipeline, payload: dict) -> float:
    """Score one request payload."""

    frame = pd.DataFrame([payload])
    return float(pipeline.predict_proba(frame)[0, 1])


def summarise_feature_columns() -> dict[str, list[str]]:
    """Expose the columns that the model expects."""

    return {
        "categorical": MODEL_CATEGORICAL_COLUMNS.copy(),
        "numeric": MODEL_NUMERIC_COLUMNS.copy(),
        "derived": [
            "billing_pressure",
            "support_intensity",
            "usage_gap",
            "health_gap",
            "renewal_pressure",
            "log_mrr",
            "log_api_calls",
        ],
        "indicators": [f"{column}_missing" for column in MODEL_NUMERIC_COLUMNS],
    }


def training_frame_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the full raw dataset for experimentation or training."""

    return prepare_base_frame(df)
