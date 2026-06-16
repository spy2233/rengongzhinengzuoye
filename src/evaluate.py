"""Evaluate a saved router model on the test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_ml_model.joblib"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"


def evaluate(model_path: Path = MODEL_PATH, test_path: Path = TEST_PATH) -> pd.DataFrame:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run src/train_ml.py first.")
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found: {test_path}. Run src/preprocess.py first.")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)
    y_true = test_df["agent_label"].astype(str)
    y_pred = model.predict(test_df["instruction_clean"].astype(str))

    metrics = pd.DataFrame(
        [
            {
                "model_path": str(model_path),
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
                "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            }
        ]
    )
    metrics.to_csv(TABLE_DIR / "evaluation_results.csv", index=False, encoding="utf-8-sig")
    report = classification_report(y_true, y_pred, zero_division=0)
    (TABLE_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print(metrics.to_string(index=False))
    print(report)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved ML router on test split.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to a joblib model.")
    parser.add_argument("--test", type=Path, default=TEST_PATH, help="Path to test CSV.")
    args = parser.parse_args()
    evaluate(args.model, args.test)


if __name__ == "__main__":
    main()
