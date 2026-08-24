#!/usr/bin/env python
"""Stage 3: PCA-based weighted K-means++ clustering for vertical/east-west time series."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from kneed import KneeLocator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_timeseries(folder: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No time-series CSV files found in {folder}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    ts_cols = [c for c in df.columns if str(c).startswith("D")]
    coords = df[["X", "Y"]].to_numpy(float)
    values = df[ts_cols].to_numpy(float)
    return coords, values, ts_cols


def cluster_sse(values: np.ndarray, center: np.ndarray) -> float:
    delta = values - center
    return float(np.einsum("ij,ij->", delta, delta, optimize=True))


def binary_split(
    values: np.ndarray,
    weights: np.ndarray,
    random_state: int,
    sample_size: int = 200_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(random_state)
    sample = rng.choice(len(values), size=min(len(values), sample_size), replace=False)
    model = KMeans(
        n_clusters=2,
        init="k-means++",
        random_state=rng.randint(1_000_000_000),
        n_init="auto",
        max_iter=100,
    )
    model.fit(values[sample], sample_weight=weights[sample])
    labels = model.predict(values)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    center0 = values[idx0].mean(axis=0)
    center1 = values[idx1].mean(axis=0)
    return idx0, idx1, np.vstack([center0, center1])


def bisecting_weighted_kmeans(
    values: np.ndarray,
    weights: np.ndarray,
    target_clusters: int,
    random_state: int,
) -> np.ndarray:
    """Match the fixed-target production run after diagnostic K selection."""
    rng = np.random.RandomState(random_state)
    clusters = {0: np.arange(len(values), dtype=np.int64)}
    centers = {0: values.mean(axis=0)}
    sse = {0: cluster_sse(values, centers[0])}
    ready = {0: True}
    next_id = 1
    # The paper uses max(1000, 0.0005 n) for the full dataset. A smaller floor
    # is required only for the compact public ROI.
    min_size = (
        max(1000, int(0.0005 * len(values)))
        if len(values) >= 100_000
        else max(20, int(0.0005 * len(values)))
    )

    while len(clusters) < target_clusters:
        candidates = [key for key in clusters if ready.get(key, True)]
        if not candidates:
            raise RuntimeError("No demo cluster can be split to the requested target.")
        cluster_id = max(candidates, key=lambda key: sse[key])
        member_index = clusters[cluster_id]
        idx0_local, idx1_local, split_centers = binary_split(
            values[member_index],
            weights[member_index],
            random_state=rng.randint(1_000_000_000),
        )
        if min(len(idx0_local), len(idx1_local)) < min_size:
            ready[cluster_id] = False
            continue
        idx0 = member_index[idx0_local]
        idx1 = member_index[idx1_local]
        clusters[cluster_id] = idx0
        centers[cluster_id] = split_centers[0]
        sse[cluster_id] = cluster_sse(values[idx0], split_centers[0])
        ready[cluster_id] = True
        clusters[next_id] = idx1
        centers[next_id] = split_centers[1]
        sse[next_id] = cluster_sse(values[idx1], split_centers[1])
        ready[next_id] = True
        next_id += 1

    labels = np.empty(len(values), dtype=np.int32)
    for label, cluster_id in enumerate(sorted(clusters)):
        labels[clusters[cluster_id]] = label
    return labels


def reorder_by_mean(timeseries: np.ndarray, labels: np.ndarray) -> np.ndarray:
    groups = np.unique(labels)
    group_means = np.array([np.nanmean(timeseries[labels == group]) for group in groups])
    order = groups[np.argsort(group_means)]
    mapping = {old: new + 1 for new, old in enumerate(order)}
    return np.array([mapping[label] for label in labels], dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description="PCA + weighted K-means++ clustering.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--tag", required=True, choices=["Vertical", "EastWest"])
    parser.add_argument("--variance-threshold", type=float, default=0.90)
    parser.add_argument("--clusters", type=int, default=None, help="Final cluster number for the demo run.")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    coords, values, ts_cols = read_timeseries(args.input_dir)
    # Match the full workflow: standardize each pixel through time so that PCA
    # emphasizes trajectory shape rather than absolute offset or scale.
    row_mean = np.nanmean(values, axis=1, keepdims=True)
    row_std = np.nanstd(values, axis=1, keepdims=True)
    x = (values - row_mean) / (row_std + 1.0e-8)
    pca_full = PCA(svd_solver="randomized", random_state=args.random_seed).fit(x)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    below_threshold = np.where(cumulative <= args.variance_threshold)[0]
    variance_count = int(below_threshold[-1] + 1) if len(below_threshold) else 1
    component_index = np.arange(1, len(pca_full.explained_variance_ratio_) + 1)
    knee_count = KneeLocator(
        component_index,
        pca_full.explained_variance_ratio_,
        curve="convex",
        direction="decreasing",
    ).knee or 1
    n_pc = max(1, min(variance_count, int(knee_count)))
    scores = PCA(n_components=n_pc, svd_solver="randomized", random_state=args.random_seed).fit_transform(x)
    n_clusters = args.clusters or (7 if args.tag == "Vertical" else 4)
    weights = 1.0 / (np.std(values, axis=1) + 1.0e-6)
    raw_labels = bisecting_weighted_kmeans(
        scores,
        weights,
        target_clusters=n_clusters,
        random_state=args.random_seed,
    )
    labels = reorder_by_mean(values, raw_labels)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"X": coords[:, 0], "Y": coords[:, 1], "Cluster": labels})
    for i in range(scores.shape[1]):
        out[f"PC{i+1}"] = scores[:, i]
    out.to_csv(args.outdir / f"{args.tag}_clusters.csv", index=False)
    pd.DataFrame(
        {
            "component": np.arange(1, len(pca_full.explained_variance_ratio_) + 1),
            "explained_variance_ratio": pca_full.explained_variance_ratio_,
            "cumulative_variance": cumulative,
        }
    ).to_csv(args.outdir / f"{args.tag}_pca_variance.csv", index=False)
    print(f"{args.tag}: retained {n_pc} PCs and {n_clusters} clusters. Output: {args.outdir}")


if __name__ == "__main__":
    main()
