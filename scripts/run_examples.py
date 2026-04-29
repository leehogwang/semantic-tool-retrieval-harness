from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    python = sys.executable
    run([python, "scripts/create_sample_dataset.py"])
    run([python, "scripts/prepare_data.py"])
    run([python, "scripts/build_embeddings.py", "--provider", "openai"])
    run([python, "scripts/build_chroma_index.py"])
    run([python, "scripts/export_results.py", "--provider", "openai", "--tsne"])
    run([python, "scripts/run_mcp_token_experiment.py", "--provider", "openai", "--force-catalog"])


if __name__ == "__main__":
    main()
