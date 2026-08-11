#!/usr/bin/env python
"""Stage 3: PCA-based weighted K-means++ clustering for vertical/east-west time series."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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
    x = StandardScaler().fit_transform(values)
    pca_full = PCA(svd_solver="randomized", random_state=args.random_seed).fit(x)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n_pc = int(np.searchsorted(cumulative, args.variance_threshold) + 1)
    scores = PCA(n_components=n_pc, svd_solver="randomized", random_state=args.random_seed).fit_transform(x)
    n_clusters = args.clusters or (7 if args.tag == "Vertical" else 4)
    weights = 1.0 / (np.std(values, axis=1) + 1.0e-6)
    model = KMeans(n_clusters=n_clusters, init="k-means++", random_state=args.random_seed, n_init="auto")
    labels = model.fit_predict(scores, sample_weight=weights) + 1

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

