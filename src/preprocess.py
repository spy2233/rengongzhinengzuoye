"""Preprocess the Agent Skill Router dataset."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "agent_skill_router_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


PUNCT_TRANSLATION = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "！": "!",
        "？": "?",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "、": ",",
    }
)


def clean_text(text: object) -> str:
    """Remove common markup noise and normalize spaces, punctuation, and case."""

    value = "" if pd.isna(text) else str(text)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"`{1,3}[^`]*`{1,3}", " ", value)
    value = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", value)
    value = re.sub(r"\[[^\]]+\]\([^)]+\)", " ", value)
    value = re.sub(r"[#>*_\-]{2,}", " ", value)
    value = value.translate(PUNCT_TRANSLATION)
    value = value.lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    mappings: dict[str, dict[str, int]] = {}
    for column in ["agent_label", "skill_label", "risk_level", "language"]:
        encoder = LabelEncoder()
        df[f"{column}_id"] = encoder.fit_transform(df[column])
        mappings[column] = {label: int(idx) for idx, label in enumerate(encoder.classes_)}
    return df, mappings


def plot_class_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df["agent_label"].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    bars = plt.bar(counts.index, counts.values, color=["#2F6F73", "#D88C3A", "#6B5B95", "#4F8BC9", "#7A9E52"])
    plt.title("Agent Label Distribution")
    plt.xlabel("agent_label")
    plt.ylabel("count")
    plt.xticks(rotation=20, ha="right")
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, str(int(bar.get_height())), ha="center")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def preprocess_dataset(input_path: Path = DATASET_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}. Run src/data_build.py first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    required = {
        "id",
        "instruction",
        "source",
        "agent_label",
        "skill_label",
        "risk_level",
        "permission_required",
        "expected_plan",
        "language",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["instruction_clean"] = df["instruction"].apply(clean_text)
    before = len(df)
    df = df.drop_duplicates(subset=["instruction_clean", "agent_label"]).reset_index(drop=True)
    print(f"Removed duplicates: {before - len(df)}")

    df, mappings = encode_labels(df)
    with (PROCESSED_DIR / "label_mappings.json").open("w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=False, indent=2)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["agent_label"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["agent_label"],
        random_state=RANDOM_STATE,
    )

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8-sig")
    plot_class_distribution(df, FIGURE_DIR / "class_distribution.png")

    print(f"Saved train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, encode, and split the Agent Skill Router dataset.")
    parser.add_argument("--input", type=Path, default=DATASET_PATH, help="Input dataset CSV.")
    args = parser.parse_args()
    preprocess_dataset(args.input)


if __name__ == "__main__":
    main()
