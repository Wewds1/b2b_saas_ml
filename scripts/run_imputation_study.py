from __future__ import annotations

import argparse
import json

from b2b_saas_ml.constants import ARTIFACT_DIR, RAW_DATA_PATH, TARGET_COLUMN
from b2b_saas_ml.data import add_missingness_indicators, inject_missingness, load_raw_data, prepare_base_frame, sample_frame, time_split
from b2b_saas_ml.figures import save_auc_comparison_figure, save_missingness_heatmap
from b2b_saas_ml.modeling import compare_imputation_strategies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare imputation strategies under MCAR and MNAR.")
    parser.add_argument("--sample-size", type=int, default=8000)
    parser.add_argument("--rate", type=float, default=0.15)
    return parser.parse_args()


def _run_mode(frame, mode: str, rate: float, seed: int):
    injected = inject_missingness(frame, mode=mode, rate=rate, seed=seed)
    injected = add_missingness_indicators(injected)
    split = time_split(injected)
    results = compare_imputation_strategies(split.train, split.valid, split.test)
    return {
        name: {
            "valid_auc": metrics.valid_auc,
            "test_auc": metrics.test_auc,
            "train_rows": metrics.train_rows,
            "valid_rows": metrics.valid_rows,
            "test_rows": metrics.test_rows,
        }
        for name, metrics in results.items()
    }


def main() -> None:
    args = parse_args()
    raw = load_raw_data(RAW_DATA_PATH)
    frame = prepare_base_frame(raw)
    frame = sample_frame(frame, size=args.sample_size, seed=2026)
    save_missingness_heatmap(frame)
    mcar = _run_mode(frame, "mcar", args.rate, seed=123)
    mnar = _run_mode(frame, "mnar", args.rate, seed=456)
    results = {"mcar": mcar, "mnar": mnar, "sample_size": len(frame), "rate": args.rate}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "imputation_experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_auc_comparison_figure(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

