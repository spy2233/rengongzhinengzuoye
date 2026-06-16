"""Run the complete Agent Skill Router pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(name: str, command: list[str]) -> None:
    print(f"\n=== {name} ===", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Step failed: {name}. Command: {' '.join(command)}")


def main() -> None:
    python = sys.executable
    steps = [
        ("Build dataset", [python, "src/data_build.py"]),
        ("Preprocess dataset", [python, "src/preprocess.py"]),
        ("Train traditional ML models", [python, "src/train_ml.py"]),
        ("Train optional BERT/fallback model", [python, "src/train_bert.py"]),
        ("Evaluate best ML model", [python, "src/evaluate.py"]),
    ]

    try:
        for name, command in steps:
            run_step(name, command)
    except Exception as exc:
        print(f"\nPipeline stopped with a clear error: {exc}", flush=True)
        sys.exit(1)

    print("\nAll steps completed. Reports, figures, tables, and models are ready.", flush=True)


if __name__ == "__main__":
    main()
