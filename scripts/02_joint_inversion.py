#!/usr/bin/env python
"""Stage 2: jointly invert matched ascending/descending LOS to vertical/east-west time series."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve


def make_timeline(asc_dates: list[pd.Timestamp], desc_dates: list[pd.Timestamp]) -> list[pd.Timestamp]:
    start = max(min(asc_dates), min(desc_dates))
    end = min(max(asc_dates), max(desc_dates))
    return sorted(d for d in set(asc_dates + desc_dates) if start <= d <= end)


def regularization_matrix(n_times: int, order: int) -> np.ndarray:
    if order == 0:
        return np.eye(n_times)
    if order == 1:
        r = np.zeros((n_times - 1, n_times))
        for i in range(n_times - 1):
            r[i, i] = -1.0
            r[i, i + 1] = 1.0
        return r
    if order == 2:
        r = np.zeros((max(n_times - 2, 0), n_times))
        for i in range(1, n_times - 1):
            r[i - 1, i - 1] = 1.0
            r[i - 1, i] = -2.0
            r[i - 1, i + 1] = 1.0
        return r
    raise ValueError("regularization order must be 0, 1, or 2")


def parse_dates(cols: list[str]) -> list[pd.Timestamp]:
    return [pd.to_datetime(c[1:], format="%Y%m%d") for c in cols]


def solve_file(path: Path, out_v: Path, out_e: Path, args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = list(df.columns)
    split = cols.index("X_DESC")
    asc_cols = cols[2:split]
    desc_cols = cols[split + 2 :]
    asc_dates = parse_dates(asc_cols)
    desc_dates = parse_dates(desc_cols)
    timeline = make_timeline(asc_dates, desc_dates)
    n = len(timeline)
    idx = {t: i for i, t in enumerate(timeline)}

    cos_a, sin_a = np.cos(np.deg2rad(args.inc_asc)), np.sin(np.deg2rad(args.inc_asc))
    cos_d, sin_d = np.cos(np.deg2rad(args.inc_desc)), -np.sin(np.deg2rad(args.inc_desc))

    rows = []
    for date in asc_dates:
        if date in idx:
            row = np.zeros(2 * n)
            k = idx[date]
            row[2 * k] = cos_a
            row[2 * k + 1] = sin_a
            rows.append(row)
    for date in desc_dates:
        if date in idx:
            row = np.zeros(2 * n)
            k = idx[date]
            row[2 * k] = cos_d
            row[2 * k + 1] = sin_d
            rows.append(row)
    a_data = np.vstack(rows)

    reg = regularization_matrix(n, args.reg_order)
    if reg.size:
        a_reg = np.zeros((2 * reg.shape[0], 2 * n))
        a_reg[: reg.shape[0], 0::2] = reg
        a_reg[reg.shape[0] :, 1::2] = reg
        a = np.vstack([a_data, np.sqrt(args.lam) * a_reg])
        zeros = np.zeros(a_reg.shape[0])
    else:
        a = a_data
        zeros = np.zeros(0)
    factor = cho_factor(a.T @ a)

    asc_values = df[asc_cols].to_numpy(float)
    desc_values = df[desc_cols].to_numpy(float)
    asc_values -= asc_values[:, [0]]
    desc_values -= desc_values[:, [0]]
    coords = df[["X_ASC", "Y_ASC"]].to_numpy(float)

    out_cols = ["X", "Y"] + [d.strftime("D%Y%m%d") for d in timeline]
    v_rows = []
    e_rows = []
    diagnostics = []
    for start in range(0, len(df), args.chunk_size):
        end = min(start + args.chunk_size, len(df))
        b_parts = []
        for j, date in enumerate(asc_dates):
            if date in idx:
                b_parts.append(asc_values[start:end, j])
        for j, date in enumerate(desc_dates):
            if date in idx:
                b_parts.append(desc_values[start:end, j])
        b = np.stack(b_parts, axis=1)
        if zeros.size:
            b = np.hstack([b, np.tile(np.sqrt(args.lam) * zeros, (b.shape[0], 1))])
        x = cho_solve(factor, a.T @ b.T)
        vertical = x[0::2] - x[0]
        eastwest = x[1::2] - x[1]
        for local_i, global_i in enumerate(range(start, end)):
            xy = coords[global_i]
            v_rows.append([xy[0], xy[1], *vertical[:, local_i]])
            e_rows.append([xy[0], xy[1], *eastwest[:, local_i]])
            diagnostics.append([xy[0], xy[1], args.reg_order, args.lam, a_data.shape[0], n])

    out_v.parent.mkdir(parents=True, exist_ok=True)
    out_e.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(v_rows, columns=out_cols).to_csv(out_v, index=False)
    pd.DataFrame(e_rows, columns=out_cols).to_csv(out_e, index=False)
    return pd.DataFrame(diagnostics, columns=["X", "Y", "reg_order", "lambda", "n_obs", "n_times"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint LOS inversion.")
    parser.add_argument("--matched-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--lam", type=float, default=0.3)
    parser.add_argument("--reg-order", type=int, default=2)
    parser.add_argument("--inc-asc", type=float, default=39.0, help="Ascending incidence angle in degrees.")
    parser.add_argument("--inc-desc", type=float, default=39.0, help="Descending incidence angle in degrees.")
    parser.add_argument("--chunk-size", type=int, default=10000)
    args = parser.parse_args()

    matched_files = sorted(args.matched_dir.glob("matched_interp_part*.csv"))
    if not matched_files:
        raise FileNotFoundError(f"No matched files found in {args.matched_dir}")
    diagnostics = []
    for path in matched_files:
        stem = path.stem
        diagnostics.append(
            solve_file(
                path,
                args.outdir / "Vv" / f"{stem}_VV.csv",
                args.outdir / "Vh" / f"{stem}_VH.csv",
                args,
            )
        )
    pd.concat(diagnostics, ignore_index=True).to_csv(args.outdir / "diagnostics_fixed.csv", index=False)
    print(f"Joint inversion finished. Output: {args.outdir}")


if __name__ == "__main__":
    main()

