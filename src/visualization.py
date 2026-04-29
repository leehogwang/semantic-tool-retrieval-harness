from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def create_tsne_plot(
    df: pd.DataFrame,
    embeddings: list[list[float]],
    output_path: Path,
    perplexity: int = 20,
) -> Path:
    if len(embeddings) < 5:
        raise ValueError("Need at least 5 embeddings for t-SNE.")
    matrix = np.asarray(embeddings, dtype=float)
    perplexity = min(perplexity, max(2, len(embeddings) - 1))
    coords = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto", perplexity=perplexity).fit_transform(
        matrix
    )
    plot_df = pd.DataFrame(coords, columns=["x", "y"])
    plot_df["category"] = df["category"].astype(str).values

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    for category, group in plot_df.groupby("category"):
        plt.scatter(group["x"], group["y"], label=category, s=24, alpha=0.78)
    plt.title("t-SNE visualization of tool-use query embeddings")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(fontsize=7, loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path
