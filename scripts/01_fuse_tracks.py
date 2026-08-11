#!/usr/bin/env python
"""Stage 1: spatially match ascending and descending LOS time series.

The script builds a Delaunay triangulation from descending-track points and
interpolates descending LOS time series to ascending-track locations using
barycentric coordinates. Points outside valid triangles are optionally matched
to the nearest descending point within a distance threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay, cKDTree


def read_parts(path: Path, max_rows: int | None = None, random_seed: int = 42) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path, nrows=max_rows)
    files = sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {path}")
    df = pd.concat((pd.read_csv(file) for file in files), ignore_index=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(max_rows, random_state=random_seed).sort_values(["Y", "X"]).reset_index(drop=True)
    return df


def date_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("D") and len(str(c)) == 9]
    if not cols:
        raise ValueError("No date columns like DYYYYMMDD were found.")
    return cols


def knee_index(y: np.ndarray) -> int:
    dy = np.gradient(y)
    ddy = np.gradient(dy)
    return int(np.argmax(np.abs(ddy)))


def determine_max_edge(desc_xy: np.ndarray, percentile: float, smooth_sigma: float, outdir: Path) -> float:
    tri_all = Delaunay(desc_xy)
    edges = []
    for simplex in tri_all.simplices:
        pts = desc_xy[simplex]
        edges.extend(np.linalg.norm(pts[i] - pts[j]) for i in range(3) for j in range(i + 1, 3))
    edges = np.sort(np.asarray(edges, dtype=float))
    if edges.size == 0:
        raise RuntimeError("Empty edge-length array.")
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"edge_length_m": edges}).to_csv(outdir / "edges.csv", index=False)
    q = float(np.percentile(edges, percentile))
    smoothed = gaussian_filter1d(edges, sigma=smooth_sigma)
    k = float(smoothed[knee_index(smoothed)])
    return min(q, k)


def barycentric_weights(point: np.ndarray, triangle: np.ndarray) -> np.ndarray | None:
    mat = np.hstack([triangle, np.ones((3, 1))])
    try:
        return np.linalg.solve(mat.T, np.array([point[0], point[1], 1.0]))
    except np.linalg.LinAlgError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse ascending and descending LOS time series.")
    parser.add_argument("--asc", required=True, type=Path, help="Ascending CSV file or directory.")
    parser.add_argument("--desc", required=True, type=Path, help="Descending CSV file or directory.")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--max-edge", type=float, default=None, help="Optional fixed maximum Delaunay edge length in metres.")
    parser.add_argument("--edge-percentile", type=float, default=99.5)
    parser.add_argument("--smooth-sigma", type=float, default=3.0)
    parser.add_argument("--nearest-threshold", type=float, default=100.0)
    parser.add_argument("--max-asc-points", type=int, default=None, help="Optional point cap for quick demo runs.")
    parser.add_argument("--max-desc-points", type=int, default=None, help="Optional point cap for quick demo runs.")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    asc = read_parts(args.asc, max_rows=args.max_asc_points, random_seed=args.random_seed)
    desc = read_parts(args.desc, max_rows=args.max_desc_points, random_seed=args.random_seed)
    asc_cols = date_columns(asc)
    desc_cols = date_columns(desc)

    asc_xy = asc[["X", "Y"]].to_numpy(float)
    desc_xy = desc[["X", "Y"]].to_numpy(float)
    tri = Delaunay(desc_xy)
    simplices = tri.simplices
    auto_edge = determine_max_edge(desc_xy, args.edge_percentile, args.smooth_sigma, args.outdir)
    max_edge = float(args.max_edge) if args.max_edge is not None else auto_edge

    tri_pts = desc_xy[simplices]
    e01 = np.linalg.norm(tri_pts[:, 0] - tri_pts[:, 1], axis=1)
    e12 = np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 2], axis=1)
    e20 = np.linalg.norm(tri_pts[:, 2] - tri_pts[:, 0], axis=1)
    valid_tri = np.maximum.reduce([e01, e12, e20]) <= max_edge

    tree = cKDTree(desc_xy)
    simplex_ids = tri.find_simplex(asc_xy)
    records: list[list[float]] = []
    matched = 0
    part = 1
    columns = ["X_ASC", "Y_ASC"] + asc_cols + ["X_DESC", "Y_DESC"] + desc_cols

    def flush() -> None:
        nonlocal part, records
        if not records:
            return
        pd.DataFrame(records, columns=columns).to_csv(args.outdir / f"matched_interp_part{part:04d}.csv", index=False)
        part += 1
        records = []

    for i, xy in enumerate(asc_xy):
        sid = int(simplex_ids[i])
        desc_series = None
        if sid >= 0 and valid_tri[sid]:
            simplex = simplices[sid]
            weights = barycentric_weights(xy, desc_xy[simplex])
            if weights is not None:
                desc_series = weights @ desc.loc[simplex, desc_cols].to_numpy(float)
        if desc_series is None:
            dist, j = tree.query(xy)
            if dist > args.nearest_threshold:
                continue
            desc_series = desc.loc[int(j), desc_cols].to_numpy(float)

        asc_series = asc.loc[i, asc_cols].to_numpy(float)
        records.append([xy[0], xy[1], *asc_series, xy[0], xy[1], *desc_series])
        matched += 1
        if len(records) >= args.chunk_size:
            flush()
    flush()

    pd.DataFrame(
        {
            "ascending_points": [len(asc)],
            "descending_points": [len(desc)],
            "matched_points": [matched],
            "max_edge_m": [max_edge],
            "max_edge_mode": ["fixed" if args.max_edge is not None else "automatic"],
            "nearest_threshold_m": [args.nearest_threshold],
        }
    ).to_csv(args.outdir / "stage1_summary.csv", index=False)
    print(f"Matched {matched:,} points. Output: {args.outdir}")


if __name__ == "__main__":
    main()
