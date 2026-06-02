from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from b2b_saas_ml.constants import ARTIFACT_DIR, RAW_DATA_PATH, TARGET_COLUMN
from b2b_saas_ml.data import load_raw_data, prepare_base_frame, sample_frame, time_split
from b2b_saas_ml.figures import save_target_balance_figure
from b2b_saas_ml.modeling import compare_imputation_strategies, save_model, train_final_model, select_best_strategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the deployment churn model.")
    parser.add_argument("--sample-size", type=int, default=30000, help="Rows to sample before training.")
    parser.add_argument(
        "--strategy",
        type=str,
        default="auto",
        choices=["auto", "simple", "knn", "iterative"],
        help="Use auto to pick the best strategy on validation AUC.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_raw_data(RAW_DATA_PATH)
    frame = prepare_base_frame(raw)
    frame = sample_frame(frame, size=args.sample_size, seed=2026)
    save_target_balance_figure(frame)
    selected_strategy = args.strategy
    strategy_summary = None
    if args.strategy == "auto":
        split = time_split(frame)
        summary = compare_imputation_strategies(split.train, split.valid, split.test)
        selected_strategy = select_best_strategy(summary)
        strategy_summary = {
            name: {
                "valid_auc": metrics.valid_auc,
                "test_auc": metrics.test_auc,
            }
            for name, metrics in summary.items()
        }
    model, metrics = train_final_model(frame, strategy=selected_strategy)  # type: ignore[arg-type]
    metadata = {
        "target": TARGET_COLUMN,
        "source": str(RAW_DATA_PATH),
        "sample_size": len(frame),
        "strategy": selected_strategy,
        "selection_mode": args.strategy,
        "metrics": metrics,
    }
    if strategy_summary is not None:
        metadata["strategy_summary"] = strategy_summary
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    save_model(model, metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
