"""Optional BERT/RoBERTa-style training with a robust local fallback.

The script first tries to fine-tune a local Transformers model. If the model is
not available or the environment cannot support it, it trains a lightweight
TF-IDF + SGD classifier while still writing the required curves, metrics, and
model artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
BERT_DIR = PROJECT_ROOT / "models" / "bert_router"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = [PROCESSED_DIR / name for name in ["train.csv", "val.csv", "test.csv"]]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split files: {missing}. Run src/preprocess.py first.")
    return tuple(pd.read_csv(path) for path in paths)  # type: ignore[return-value]


def save_curves(losses: list[float], accuracies: list[float], prefix: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", color="#C44E52")
    plt.xlabel("epoch")
    plt.ylabel("validation loss")
    plt.title(f"{prefix} Loss Curve")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "bert_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(accuracies) + 1), accuracies, marker="o", color="#2F6F73")
    plt.xlabel("epoch")
    plt.ylabel("validation accuracy")
    plt.title(f"{prefix} Accuracy Curve")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "bert_accuracy_curve.png", dpi=200)
    plt.close()


def metric_row(backend: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    return {
        "model": backend,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_fallback(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, epochs: int) -> pd.DataFrame:
    """Train a CPU-friendly fallback classifier and save it under models/bert_router."""

    print("Using fallback: TF-IDF + SGDClassifier(log_loss).")
    BERT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df["agent_label"].astype(str))
    y_val = encoder.transform(val_df["agent_label"].astype(str))
    y_test = encoder.transform(test_df["agent_label"].astype(str))

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=20000)
    x_train = vectorizer.fit_transform(train_df["instruction_clean"].astype(str))
    x_val = vectorizer.transform(val_df["instruction_clean"].astype(str))
    x_test = vectorizer.transform(test_df["instruction_clean"].astype(str))

    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=1,
        tol=None,
        random_state=RANDOM_STATE,
        learning_rate="optimal",
    )
    classes = np.arange(len(encoder.classes_))
    losses: list[float] = []
    accuracies: list[float] = []

    rng = np.random.default_rng(RANDOM_STATE)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(x_train.shape[0])
        clf.partial_fit(x_train[order], y_train[order], classes=classes)
        val_proba = clf.predict_proba(x_val)
        val_pred = np.argmax(val_proba, axis=1)
        losses.append(float(log_loss(y_val, val_proba, labels=classes)))
        accuracies.append(float(accuracy_score(y_val, val_pred)))
        print(f"fallback epoch {epoch}: val_loss={losses[-1]:.4f}, val_acc={accuracies[-1]:.4f}")

    test_pred = clf.predict(x_test)
    row = metric_row("fallback_tfidf_sgd", y_test, test_pred)
    results = pd.DataFrame([row])
    results.to_csv(TABLE_DIR / "bert_results.csv", index=False, encoding="utf-8-sig")
    save_curves(losses, accuracies, "Fallback")

    joblib.dump({"vectorizer": vectorizer, "classifier": clf, "label_encoder": encoder}, BERT_DIR / "fallback_tfidf_sgd.joblib")
    with (BERT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": "fallback_tfidf_sgd",
                "classes": encoder.classes_.tolist(),
                "reason": "Used when local Transformers model is unavailable or training fails.",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(results.to_string(index=False))
    return results


def train_transformers(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_name: str,
    epochs: int,
    max_length: int,
    allow_download: bool,
) -> pd.DataFrame:
    """Fine-tune a local Transformers model. Raises on failure so caller can fallback."""

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    local_files_only = not allow_download
    encoder = LabelEncoder()
    train_labels = encoder.fit_transform(train_df["agent_label"].astype(str))
    val_labels = encoder.transform(val_df["agent_label"].astype(str))
    test_labels = encoder.transform(test_df["agent_label"].astype(str))

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(encoder.classes_),
        local_files_only=local_files_only,
    )

    class TextDataset(Dataset):
        def __init__(self, texts: pd.Series, labels: np.ndarray) -> None:
            self.texts = texts.astype(str).tolist()
            self.labels = labels

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            enc = tokenizer(
                self.texts[idx],
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            item = {key: value.squeeze(0) for key, value in enc.items()}
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(TextDataset(train_df["instruction_clean"], train_labels), batch_size=8, shuffle=True)
    val_loader = DataLoader(TextDataset(val_df["instruction_clean"], val_labels), batch_size=16)
    test_loader = DataLoader(TextDataset(test_df["instruction_clean"], test_labels), batch_size=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    losses: list[float] = []
    accuracies: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        val_losses: list[float] = []
        val_preds: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["labels"].numpy().tolist()
                batch = {key: value.to(device) for key, value in batch.items()}
                output = model(**batch)
                val_losses.append(float(output.loss.item()))
                val_preds.extend(torch.argmax(output.logits, dim=1).cpu().numpy().tolist())
        losses.append(float(np.mean(val_losses)))
        accuracies.append(float(accuracy_score(val_labels, val_preds)))
        print(f"transformers epoch {epoch}: val_loss={losses[-1]:.4f}, val_acc={accuracies[-1]:.4f}")

    model.eval()
    test_preds: list[int] = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            test_preds.extend(torch.argmax(output.logits, dim=1).cpu().numpy().tolist())

    BERT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(BERT_DIR)
    tokenizer.save_pretrained(BERT_DIR)
    with (BERT_DIR / "label_classes.json").open("w", encoding="utf-8") as f:
        json.dump(encoder.classes_.tolist(), f, ensure_ascii=False, indent=2)
    with (BERT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"backend": "transformers", "model_name": model_name}, f, indent=2)

    results = pd.DataFrame([metric_row("transformers_local_finetune", np.array(test_labels), np.array(test_preds))])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLE_DIR / "bert_results.csv", index=False, encoding="utf-8-sig")
    save_curves(losses, accuracies, "BERT")
    print(results.to_string(index=False))
    return results


def train_bert_like(args: argparse.Namespace) -> pd.DataFrame:
    train_df, val_df, test_df = load_data()
    model_name = args.model_name or os.environ.get("BERT_MODEL_NAME", "")
    allow_download = args.allow_download or os.environ.get("ALLOW_MODEL_DOWNLOAD") == "1"

    if model_name:
        try:
            return train_transformers(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                model_name=model_name,
                epochs=args.epochs,
                max_length=args.max_length,
                allow_download=allow_download,
            )
        except Exception as exc:
            print(f"Transformers training failed, falling back. Reason: {exc}")
    else:
        print("No local Transformers model specified. Set --model-name or BERT_MODEL_NAME to enable fine-tuning.")
    return train_fallback(train_df, val_df, test_df, epochs=max(2, args.epochs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train optional BERT/RoBERTa router or fallback model.")
    parser.add_argument("--model-name", type=str, default="", help="Local or Hugging Face model name/path.")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs.")
    parser.add_argument("--max-length", type=int, default=96, help="Tokenizer max sequence length.")
    parser.add_argument("--allow-download", action="store_true", help="Allow Transformers to download model files.")
    args = parser.parse_args()
    train_bert_like(args)


if __name__ == "__main__":
    main()
