"""Train and evaluate Water Quality ML models and save the best pipeline as a .pkl file."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python backend/train_model.py` or `python train_model.py`
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml_utils import EVALUATION_FILE, MODEL_FILE, train_and_evaluate


def main() -> None:
    print("Training Water Quality Prediction pipelines (no data leakage)...")
    evaluation = train_and_evaluate(test_size=0.2, random_state=42, save_artifacts=True)

    split = evaluation["split_info"]
    print(
        f"\nDataset Split: {split['total_samples']} total | "
        f"{split['train_samples']} train | {split['test_samples']} test (stratified)"
    )
    print(f"Best Model Selected: {evaluation['best_model']}\n")
    print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    print("-" * 76)
    for model in evaluation["models"]:
        print(
            f"{model['name']:<22} "
            f"{model['accuracy']:>10.4f} "
            f"{model['precision']:>10.4f} "
            f"{model['recall']:>10.4f} "
            f"{model['f1_score']:>10.4f} "
            f"{(model['roc_auc'] or 0.0):>10.4f}"
        )

    print(f"\nSaved best model (.pkl): {MODEL_FILE}")
    print(f"Saved evaluation metrics: {EVALUATION_FILE}")


if __name__ == "__main__":
    main()
