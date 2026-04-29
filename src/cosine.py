from __future__ import annotations

from pathlib import Path

import numpy as np
def cosine_similarity_manual(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """
    cos(theta) = (A · B) / (||A|| ||B||)

    A · B는 두 벡터의 내적이다. ||A||와 ||B||는 각 벡터의 크기이다.
    코사인 유사도는 두 벡터의 방향이 얼마나 비슷한지를 나타낸다.
    값이 1에 가까울수록 의미적으로 유사하고, 0에 가까울수록 관련성이 낮다.
    0벡터는 방향을 정의할 수 없으므로 명확한 예외를 발생시킨다.
    """

    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    if va.shape != vb.shape:
        raise ValueError(f"Vector shapes differ: {va.shape} != {vb.shape}")
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    dot_product = float(np.dot(va, vb))
    return dot_product / (norm_a * norm_b)


def cosine_distance_manual(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Cosine distance is 1 - cosine similarity."""

    return 1.0 - cosine_similarity_manual(a, b)


def validate_against_sklearn(vectors: np.ndarray, tolerance: float = 1e-6) -> dict:
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] < 2:
        raise ValueError("vectors must be a 2D array with at least two rows.")
    manual = np.zeros((vectors.shape[0], vectors.shape[0]), dtype=float)
    for i in range(vectors.shape[0]):
        for j in range(vectors.shape[0]):
            manual[i, j] = cosine_similarity_manual(vectors[i], vectors[j])
    library = sklearn_cosine_similarity(vectors)
    max_abs_diff = float(np.max(np.abs(manual - library)))
    return {
        "passed": bool(max_abs_diff <= tolerance),
        "max_abs_diff": max_abs_diff,
        "manual": manual,
        "sklearn": library,
    }


def write_validation_report(vectors: np.ndarray, output_path: Path) -> dict:
    result = validate_against_sklearn(vectors)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("Cosine similarity manual implementation validation\n")
        handle.write(f"passed: {result['passed']}\n")
        handle.write(f"max_abs_diff: {result['max_abs_diff']:.10f}\n")
        handle.write("formula: cos(theta) = (A dot B) / (||A|| ||B||)\n")
    return result
