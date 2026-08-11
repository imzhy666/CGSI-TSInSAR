#!/usr/bin/env python
"""Prepare a compact open-data sample from full ascending/descending LOS CSV files.

This helper is for authors who have access to the full local processing outputs.
It creates a smaller reproducibility-demo subset with many spatial points but a
thinned temporal axis, keeping file size suitable for public archiving.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def natural_key(path: Path) -> list[object]:
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", path.name)]


def date_subset(columns: list[str], stride: int) -> list[str]:
    dates = [c for c in columns if str(c).startswith("D") and len(str(c)) == 9]
    if not dates:
        raise ValueError("No DYYYYMMDD date columns found.")
    keep = dates[::stride]
    if dates[-1] not in keep:
        keep.append(dates[-1])
    return keep


def prepare_track(src_dir: Path, out_dir: Path, args: argparse.Namespace) -> None:
    files = sorted(src_dir.glob("processed_data_part_*.csv"), key=natural_key)
    if args.n_parts is not None:
        files = files[: args.n_parts]
    if not files:
        raise FileNotFoundError(f"No processed_data_part_*.csv files found in {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in files:
        header = pd.read_csv(path, nrows=0)
        keep_cols = [c for c in ["X", "Y", "Lon", "Lat"] if c in header.columns] + date_subset(list(header.columns), args.date_stride)
        df = pd.read_csv(path, usecols=keep_cols)
        if args.xmin is not None:
            df = df[df["X"].between(args.xmin, args.xmax) & df["Y"].between(args.ymin, args.ymax)]
        if df.empty:
            continue
        written += 1
        out_file = out_dir / f"processed_data_part_{written:03d}.csv"
        df.to_csv(out_file, index=False)
        print(f"{path.name} -> {out_file} ({len(df):,} rows)")
        if args.max_points is not None and sum(1 for _ in out_dir.glob("processed_data_part_*.csv")):
            total = sum(pd.read_csv(f, usecols=["X"]).shape[0] for f in out_dir.glob("processed_data_part_*.csv"))
            if total >= args.max_points:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Create compact sample data for the reproducible code package.")
    parser.add_argument("--asc-src", required=True, type=Path)
    parser.add_argument("--desc-src", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--n-parts", type=int, default=None, help="Optional maximum number of full parts to scan.")
    parser.add_argument("--date-stride", type=int, default=6, help="Keep one date every N acquisitions plus the last date.")
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument("--max-points", type=int, default=None, help="Optional approximate point cap per track.")
    args = parser.parse_args()

    if (args.xmin is None) != (args.xmax is None) or (args.ymin is None) != (args.ymax is None):
        raise ValueError("Set all ROI bounds: --xmin --xmax --ymin --ymax")
    prepare_track(args.asc_src, args.outdir / "ascending", args)
    prepare_track(args.desc_src, args.outdir / "descending", args)
    print(f"Sample data written to {args.outdir}")


if __name__ == "__main__":
    main()
