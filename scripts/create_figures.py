from __future__ import annotations

import json

from b2b_saas_ml.constants import ARTIFACT_DIR, RAW_DATA_PATH
from b2b_saas_ml.data import load_raw_data, prepare_base_frame, sample_frame
from b2b_saas_ml.figures import save_auc_comparison_figure, save_missingness_heatmap, save_target_balance_figure


def main() -> None:
    raw = load_raw_data(RAW_DATA_PATH)
    frame = prepare_base_frame(raw)
    sample = sample_frame(frame, size=4000, seed=2026)
    save_target_balance_figure(sample)
    save_missingness_heatmap(sample)
    results_path = ARTIFACT_DIR / "imputation_experiment_results.json"
    if results_path.exists():
        save_auc_comparison_figure(json.loads(results_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()

