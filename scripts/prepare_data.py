from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import prepare_dataset


def main() -> None:
    df = prepare_dataset()
    print(f"Prepared {len(df)} rows at data/processed/tool_tasks.csv")
    print("Columns:", ", ".join(df.columns))


if __name__ == "__main__":
    main()

