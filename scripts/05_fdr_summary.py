#!/usr/bin/env python
"""Stage 5: component-specific matched tests and BY-FDR summaries."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as fdist


def by_mask(p_values: np.ndarray, q: float) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    valid = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    idx = np.where(valid)[0]
    if idx.size == 0:
        return out
    pv = np.clip(p[idx], np.finfo(float).tiny, 1.0)
    order = np.argsort(pv)
    m = len(pv)
    harmonic_sum = np.sum(1.0 / np.arange(1, m + 1))
    threshold = q * np.arange(1, m + 1) / (m * harmonic_sum)
    passed = pv[order] <= threshold
    if passed.any():
        k = np.max(np.where(passed)[0])
        out[idx[order[: k + 1]]] = True
    return out


def parse_parts(model: str) -> list[str]:
    model = str(model)
    if model in {"T1", "", "nan", "NA"}:
        return []
    if model.startswith("T1+"):
        return [part for part in model[3:].split("+") if part]
    return [part for part in model.split("+") if part and part != "T1"]


def harmonic(t: np.ndarray, period_years: float) -> tuple[np.ndarray, np.ndarray]:
    omega = 2.0 * np.pi / period_years
    return np.sin(omega * t), np.cos(omega * t)


def design_matrix(t: np.ndarray, parts: list[str]) -> np.ndarray:
    columns: list[np.ndarray] = [np.ones_like(t), t]
    for part in parts:
        if part == "T2":
            columns.append(t**2)
        elif part == "T3":
            columns.extend(harmonic(t, 1.0))
        elif part == "T4":
            columns.extend(harmonic(t, 1.0))
            columns.extend(harmonic(t, 0.5))
        elif part == "T5":
            sine, cosine = harmonic(t, 1.0)
            columns.extend([sine, cosine, t * sine, t * cosine])
        elif part.startswith("T6#"):
            breakpoint = int(part.split("#", 1)[1])
            columns.append(np.maximum(0.0, t - t[breakpoint]))
    return np.column_stack(columns).astype(float)


def ar1_whiten(y: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = y - float(np.nanmean(y))
    differences = np.diff(centered)
    numerator = float(np.dot(differences[1:], differences[:-1]))
    denominator = float(np.dot(differences[:-1], differences[:-1]) + 1.0e-12)
    rho = float(np.clip(numerator / denominator, -0.99, 0.99))
    scale = math.sqrt(max(1.0e-6, 1.0 - rho * rho))
    y_white = y.copy()
    matrix_white = matrix.copy()
    y_white[1:] -= rho * y_white[:-1]
    matrix_white[1:, :] -= rho * matrix_white[:-1, :]
    y_white[0] *= scale
    matrix_white[0, :] *= scale
    return y_white, matrix_white


def fit_rss(y: np.ndarray, matrix: np.ndarray) -> float:
    y_white, matrix_white = ar1_whiten(y, matrix)
    beta = np.linalg.lstsq(matrix_white, y_white, rcond=None)[0]
    residual = y_white - matrix_white @ beta
    return float(residual @ residual)


def incremental_p_value(
    y: np.ndarray,
    t: np.ndarray,
    full_parts: list[str],
    reduced_parts: list[str],
) -> float:
    full_matrix = design_matrix(t, full_parts)
    reduced_matrix = design_matrix(t, reduced_parts)
    rss_full = fit_rss(y, full_matrix)
    rss_reduced = fit_rss(y, reduced_matrix)
    added = max(full_matrix.shape[1] - reduced_matrix.shape[1], 1)
    residual_df = max(len(y) - full_matrix.shape[1], 1)
    denominator = max(rss_full / residual_df, np.finfo(float).tiny)
    f_value = ((max(rss_reduced - rss_full, 0.0)) / added) / denominator
    return float(max(fdist.sf(f_value, added, residual_df), np.finfo(float).tiny))


def load_inputs(
    result_dir: Path, time_series_dir: Path
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    result_files = sorted(result_dir.glob("*.csv"))
    series_files = sorted(time_series_dir.glob("*.csv"))
    if not result_files or not series_files:
        raise FileNotFoundError("GLS-MHT results or vertical time-series files are missing.")
    results = pd.concat((pd.read_csv(path) for path in result_files), ignore_index=True)
    series = pd.concat((pd.read_csv(path) for path in series_files), ignore_index=True)
    time_columns = [column for column in series.columns if str(column).startswith("D")]
    aligned = results[["X", "Y"]].merge(
        series[["X", "Y", *time_columns]],
        on=["X", "Y"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if aligned[time_columns].isna().all(axis=1).any():
        raise ValueError("Some GLS-MHT result coordinates have no matching time series.")
    return results, aligned[time_columns].to_numpy(float), time_columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Run component-specific BY-FDR summaries.")
    parser.add_argument("--input-dir", required=True, type=Path, help="GLS-MHT result directory.")
    parser.add_argument(
        "--timeseries-dir", required=True, type=Path, help="Vertical time-series directory."
    )
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--q", type=float, default=0.02)
    args = parser.parse_args()

    results, observations, time_columns = load_inputs(args.input_dir, args.timeseries_dir)
    dates = pd.to_datetime([column[1:] for column in time_columns], format="%Y%m%d")
    t = (dates - dates[0]).days.to_numpy(float) / 365.2422

    p_all: list[float] = []
    p_periodic: list[float] = []
    p_ramp: list[float] = []
    periodic_rows: list[int] = []
    ramp_rows: list[int] = []

    details = results[["X", "Y", "Model"]].copy()
    details["p_all"] = np.nan
    details["p_periodic_increment"] = np.nan
    details["p_ramp_increment"] = np.nan

    for row_index, model in enumerate(results["Model"].fillna("NA").astype(str)):
        parts = parse_parts(model)
        if parts:
            p_value = float(results.iloc[row_index].get("p_pixel", 1.0))
            p_all.append(p_value)
            details.at[row_index, "p_all"] = p_value

        if any(part in {"T3", "T4", "T5"} for part in parts):
            reduced = [part for part in parts if part not in {"T3", "T4", "T5"}]
            p_value = incremental_p_value(observations[row_index], t, parts, reduced)
            p_periodic.append(p_value)
            periodic_rows.append(row_index)
            details.at[row_index, "p_periodic_increment"] = p_value

        if any(part.startswith("T6#") for part in parts):
            reduced = [part for part in parts if not part.startswith("T6#")]
            p_value = incremental_p_value(observations[row_index], t, parts, reduced)
            p_ramp.append(p_value)
            ramp_rows.append(row_index)
            details.at[row_index, "p_ramp_increment"] = p_value

    total = len(results)
    families = [
        ("All selected non-baseline models vs T1", np.asarray(p_all), None),
        ("Periodic component, matched incremental test", np.asarray(p_periodic), periodic_rows),
        ("Ramp component, matched incremental test", np.asarray(p_ramp), ramp_rows),
    ]
    summary_rows = []
    for family, p_values, row_indices in families:
        rejected = by_mask(p_values, args.q)
        summary_rows.append(
            {
                "Family/test": family,
                "N tested": len(p_values),
                "Selected/all pixels (%)": 100.0 * len(p_values) / total,
                "BY rejected/selected (%)": 100.0 * rejected.mean() if len(rejected) else 0.0,
                "BY rejected/all pixels (%)": 100.0 * rejected.sum() / total,
            }
        )
        if row_indices is not None:
            column = "BY_periodic" if "Periodic" in family else "BY_ramp"
            details[column] = False
            details.loc[row_indices, column] = rejected

    args.outdir.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.outdir / f"Vertical_component_tests_BY_q{args.q:.3f}.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.outdir / "fdr_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Component-specific FDR outputs written to {args.outdir}")


if __name__ == "__main__":
    main()
