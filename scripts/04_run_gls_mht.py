#!/usr/bin/env python
"""Stage 4: pixel-wise GLS-MHT-B model identification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cgsi_tsinsar"))

from gls_mht_selector import GLSConfig, GLSMHTSelector  # noqa: E402


VERTICAL_THRESHOLDS = {
    1: {"dv_min": 0.0018, "A1_min": 0.004, "dmin": 180},
    2: {"dv_min": 0.0021, "A1_min": 0.008, "dmin": 150},
    3: {"dv_min": 0.0020, "A1_min": 0.008, "dmin": 150},
    4: {"dv_min": 0.0019, "A1_min": 0.007, "dmin": 150},
    5: {"dv_min": 0.0019, "A1_min": 0.007, "dmin": 150},
    6: {"dv_min": 0.0021, "A1_min": 0.006, "dmin": 150},
    7: {"dv_min": 0.0018, "A1_min": 0.004, "dmin": 150},
}


def date_columns(df: pd.DataFrame) -> tuple[pd.DatetimeIndex, list[str]]:
    cols = [c for c in df.columns if str(c).startswith("D") and len(str(c)) == 9]
    dates = pd.to_datetime([c[1:] for c in cols], format="%Y%m%d")
    order = np.argsort(dates)
    return pd.DatetimeIndex(dates[order]), [cols[i] for i in order]


def read_all_csvs(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pixel-wise GLS-MHT-B model identification.")
    parser.add_argument("--ts-dir", required=True, type=Path, help="Vertical time-series CSV directory.")
    parser.add_argument("--clusters", required=True, type=Path, help="Cluster-label CSV.")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--use-gls", action="store_true", default=True)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--split-every", type=int, default=20000)
    parser.add_argument("--max-points", type=int, default=None, help="Optional cap for quick demo runs.")
    args = parser.parse_args()

    ts_df = read_all_csvs(args.ts_dir)
    cl_df = pd.read_csv(args.clusters)
    time_index, ts_cols = date_columns(ts_df)
    merged = ts_df.merge(cl_df[["X", "Y", "Cluster"]], on=["X", "Y"], how="left")
    merged["Cluster"] = merged["Cluster"].fillna(1).astype(int)
    if args.max_points is not None and len(merged) > args.max_points:
        merged = merged.sample(args.max_points, random_state=args.random_seed).sort_index()

    selector = GLSMHTSelector(
        time_index=time_index,
        cfg=GLSConfig(
            use_gls=args.use_gls,
            noise_model="ar1",
            ramp_topk=10,
            ramp_refine_halfwin=2,
            ramp_full_halfwin=6,
            tc_edge_min_days=150,
            min_gap_days=180,
            ramp_pair_topk=0,
            allow_two_ramps=False,
            alpha0=0.01,
            dv_min_mm_per_yr=0.0018,
            ramp_extra_penalty=0.0,
            use_float32=True,
        ),
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    part = 1

    def flush() -> None:
        nonlocal part, rows
        if not rows:
            return
        pd.DataFrame(rows).to_csv(args.outdir / f"Vertical_GLS_MHT_part{part:04d}.csv", index=False)
        rows = []
        part += 1

    values = merged[ts_cols].to_numpy(float)
    for i, row in enumerate(merged.itertuples(index=False), start=1):
        cluster_id = int(getattr(row, "Cluster"))
        thresholds = VERTICAL_THRESHOLDS.get(cluster_id, VERTICAL_THRESHOLDS[1])
        result = selector.fit_point(values[i - 1], cluster_id=cluster_id, thresholds=thresholds)
        result.update(
            {
                "X": float(getattr(row, "X")),
                "Y": float(getattr(row, "Y")),
                "Cluster": cluster_id,
                "dv_min_used": thresholds["dv_min"],
                "A1_min_used": thresholds["A1_min"],
                "dmin_used": thresholds["dmin"],
            }
        )
        rows.append(result)
        if len(rows) >= args.split_every:
            flush()
    flush()
    print(f"Processed {len(merged):,} pixels. Output: {args.outdir}")


if __name__ == "__main__":
    main()

