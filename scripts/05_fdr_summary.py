#!/usr/bin/env python
"""Stage 5: BY-FDR summary for GLS-MHT-B outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def by_mask(p_values: np.ndarray, q: float) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    valid = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    idx = np.where(valid)[0]
    if idx.size == 0:
        return out
    pv = p[idx]
    order = np.argsort(pv)
    m = len(pv)
    harmonic = np.sum(1.0 / np.arange(1, m + 1))
    threshold = q * np.arange(1, m + 1) / (m * harmonic)
    passed = pv[order] <= threshold
    if passed.any():
        k = np.max(np.where(passed)[0])
        out[idx[order[: k + 1]]] = True
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize BY-FDR discoveries.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--q", type=float, default=0.02)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No GLS-MHT CSV files found in {args.input_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    p_col = "p_pixel" if "p_pixel" in df.columns else "p"
    if p_col not in df.columns:
        raise ValueError("No p-value column found. Expected p_pixel or p.")
    df["BY_FDR_q"] = args.q
    df["BY_significant"] = by_mask(df[p_col].to_numpy(float), args.q)

    args.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outdir / f"Vertical_GLS_MHT_BY_q{args.q:.3f}.csv", index=False)
    model_col = "Model" if "Model" in df.columns else None
    rows = [{"metric": "N_pixels", "value": len(df)}, {"metric": "BY_significant_fraction", "value": df["BY_significant"].mean()}]
    if model_col:
        for model, count in df[model_col].value_counts().items():
            rows.append({"metric": f"model_fraction_{model}", "value": count / len(df)})
    pd.DataFrame(rows).to_csv(args.outdir / "fdr_summary.csv", index=False)
    print(f"FDR summary written to {args.outdir}")


if __name__ == "__main__":
    main()

