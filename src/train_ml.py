"""Train traditional machine-learning baselines for agent routing."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = [PROCESSED_DIR / name for name in ["train.csv", "val.csv", "test.csv"]]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preprocessed split files: {missing}. Run src/preprocess.py first.")
    return tuple(pd.read_csv(path) for path in paths)  # type: ignore[return-value]


def build_pipelines() -> dict[str, Pipeline]:
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=20000)
    return {
        "tfidf_logistic_regression": Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=None,
                    ),
                ),
            ]
        ),
        "tfidf_linear_svm": Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=20000)),
                ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "tfidf_random_forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=8000)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=160,
                        max_depth=None,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def compute_metrics(y_true: pd.Series, y_pred: list[str] | pd.Series) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_model_comparison(results: pd.DataFrame, output_path: Path) -> None:
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    x = range(len(results))
    width = 0.24
    plt.figure(figsize=(10, 5))
    for idx, metric in enumerate(metrics):
        positions = [value + (idx - 1) * width for value in x]
        plt.bar(positions, results[metric], width=width, label=metric)
    plt.xticks(list(x), results["model"], rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("score")
    plt.title("Traditional ML Model Comparison")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def train_ml() -> pd.DataFrame:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_splits()
    train_eval_df = pd.concat([train_df, val_df], ignore_index=True)
    x_train = train_eval_df["instruction_clean"].astype(str)
    y_train = train_eval_df["agent_label"].astype(str)
    x_test = test_df["instruction_clean"].astype(str)
    y_test = test_df["agent_label"].astype(str)

    results: list[dict[str, float | str]] = []
    trained: dict[str, Pipeline] = {}
    for name, pipeline in build_pipelines().items():
        print(f"Training {name}...")
        pipeline.fit(x_train, y_train)
        preds = pipeline.predict(x_test)
        row: dict[str, float | str] = {"model": name}
        row.update(compute_metrics(y_test, preds))
        results.append(row)
        trained[name] = pipeline

    results_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    results_df.to_csv(TABLE_DIR / "ml_results.csv", index=False, encoding="utf-8-sig")
    plot_model_comparison(results_df, FIGURE_DIR / "model_comparison.png")

    svm = trained["tfidf_linear_svm"]
    svm_preds = svm.predict(x_test)
    labels = sorted(y_test.unique())
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        svm_preds,
        labels=labels,
        xticks_rotation=35,
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    plt.title("Linear SVM Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix_svm.png", dpi=220)
    plt.close(fig)

    best_name = str(results_df.iloc[0]["model"])
    joblib.dump(trained[best_name], MODEL_DIR / "best_ml_model.joblib")
    print(f"Best traditional model: {best_name}")
    print(results_df.to_string(index=False))
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train traditional ML baselines.")
    parser.parse_args()
    train_ml()


if __name__ == "__main__":
    main()
