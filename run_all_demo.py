#!/usr/bin/env python
"""Run the compact CGSI-TSInSAR reproducibility demo from sample data."""

from __future__ import annotations

import subprocess
import sys
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    data = ROOT / "data" / "roi_sample"
    outputs = ROOT / "outputs"
    if outputs.exists():
        resolved = outputs.resolve()
        if resolved.parent != ROOT.resolve() or resolved.name != "outputs":
            raise RuntimeError(f"Refusing to remove unexpected output path: {resolved}")
        shutil.rmtree(resolved)
    outputs.mkdir(parents=True, exist_ok=True)
    run(
        [
            PY,
            "scripts/01_fuse_tracks.py",
            "--asc",
            str(data / "ascending"),
            "--desc",
            str(data / "descending"),
            "--outdir",
            str(outputs / "01_matched"),
            "--max-edge",
            "150",
            "--max-asc-points",
            "20000",
            "--max-desc-points",
            "20000",
        ]
    )
    run(
        [
            PY,
            "scripts/02_joint_inversion.py",
            "--matched-dir",
            str(outputs / "01_matched"),
            "--outdir",
            str(outputs / "02_inversion"),
            "--lam",
            "0.3",
            "--reg-order",
            "2",
        ]
    )
    run(
        [
            PY,
            "scripts/03_cluster_timeseries.py",
            "--input-dir",
            str(outputs / "02_inversion" / "Vv"),
            "--outdir",
            str(outputs / "03_clustering" / "Vertical"),
            "--tag",
            "Vertical",
            "--clusters",
            "7",
        ]
    )
    run(
        [
            PY,
            "scripts/04_run_gls_mht.py",
            "--ts-dir",
            str(outputs / "02_inversion" / "Vv"),
            "--clusters",
            str(outputs / "03_clustering" / "Vertical" / "Vertical_clusters.csv"),
            "--outdir",
            str(outputs / "04_gls_mht"),
            "--max-points",
            "2000",
        ]
    )
    run(
        [
            PY,
            "scripts/05_fdr_summary.py",
            "--input-dir",
            str(outputs / "04_gls_mht"),
            "--timeseries-dir",
            str(outputs / "02_inversion" / "Vv"),
            "--outdir",
            str(outputs / "05_fdr"),
            "--q",
            "0.02",
        ]
    )
    print("\nDemo complete. Data products are available under outputs/.")


if __name__ == "__main__":
    main()
