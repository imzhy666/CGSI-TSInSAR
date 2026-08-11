# CGSI-TSInSAR reproducible code package

This repository contains a compact, cleaned version of the code used for the
paper:

**A Clustering-Guided Statistical Inference Workflow for Large-Area TS-InSAR
Time-Series Interpretation: A Case Study in the Menyuan Permafrost Region**

The package is designed for reproducibility review. It reproduces the main
processing logic on a public sample subset rather than the full 1.8-million-pixel
dataset. The full study used all Sentinel-1 acquisitions and all valid pixels;
the sample data are spatially and temporally reduced to keep the archive size
manageable.

## What is included

- `scripts/00_prepare_sample_data.py`: optional helper for authors to create the sample subset from full local ASC/DESC LOS CSV files.
- `scripts/01_fuse_tracks.py`: spatial matching of ascending and descending LOS time series using a descending-track Delaunay mesh.
- `scripts/02_joint_inversion.py`: joint least-squares inversion from ASC/DESC LOS to vertical and east-west time series.
- `scripts/03_cluster_timeseries.py`: PCA feature extraction and weighted K-means++ clustering.
- `scripts/04_run_gls_mht.py`: pixel-wise GLS-MHT-B model identification for the vertical component.
- `scripts/05_fdr_summary.py`: Benjamini-Yekutieli FDR summary.
- `src/cgsi_tsinsar/`: core selector and clustering utilities.
- `data/roi_sample/`: compact ROI sample input data, when generated or supplied.
- `demo_outputs/`: precomputed CSV outputs from one demo run, when supplied.
- `figures/`: selected manuscript figures documenting the workflow and clustering
  results.

The included manuscript figures are:

- `figures/Fig2_workflow.png`: overall workflow of the clustering-guided and statistically constrained TS-InSAR framework.
- `figures/Fig4_GLS_MHT_B_workflow.png`: pixel-wise GLS-MHT-B inference and BY-FDR control workflow.
- `figures/Fig8_clustering_groups.png`: vertical and east-west clustering-derived kinematic groups.

## Data format

Input ascending and descending LOS files are wide CSV tables with columns:

```text
X, Y, Lon, Lat, DYYYYMMDD, DYYYYMMDD, ...
```

`X` and `Y` are projected coordinates in metres. Date columns contain LOS
displacements in metres. The reproducibility sample is a continuous ROI
(`X = 400000-460000 m`, `Y = 4228000-4244000 m`) containing about 142,000
ascending-track points and 142,000 descending-track points, with one acquisition
kept every six dates plus the final date.

## Installation

Create a clean Python environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The tested environment used Python 3.8.19, NumPy 1.23.5, Pandas 1.5.3,
SciPy 1.10.1, and scikit-learn 1.3.2.

## Run the full demo workflow

After placing the sample ASC/DESC files under `data/roi_sample/ascending/` and
`data/roi_sample/descending/`, run:

```bash
python run_all_demo.py
```

This executes the workflow in the following order:

1. Match ascending and descending LOS points.
2. Invert matched LOS observations into vertical and east-west time series.
3. Cluster the vertical time series using PCA and weighted K-means++.
4. Run pixel-wise GLS-MHT-B model identification for the vertical component.
5. Apply BY-FDR summary statistics.

Outputs are written to `outputs/` as CSV data products and summary tables. If
`demo_outputs/` is included in the archive, it contains one precomputed run of
the same workflow for quick inspection.

## Run steps manually

```bash
python scripts/01_fuse_tracks.py --asc data/roi_sample/ascending --desc data/roi_sample/descending --outdir outputs/01_matched --max-edge 150 --max-asc-points 20000 --max-desc-points 20000
python scripts/02_joint_inversion.py --matched-dir outputs/01_matched --outdir outputs/02_inversion --lam 0.3 --reg-order 2
python scripts/03_cluster_timeseries.py --input-dir outputs/02_inversion/Vv --outdir outputs/03_clustering/Vertical --tag Vertical --clusters 7
python scripts/04_run_gls_mht.py --ts-dir outputs/02_inversion/Vv --clusters outputs/03_clustering/Vertical/Vertical_clusters.csv --outdir outputs/04_gls_mht --max-points 2000
python scripts/05_fdr_summary.py --input-dir outputs/04_gls_mht --outdir outputs/05_fdr --q 0.02
```

`--max-points` in Stage 4 is used only to keep the public demo fast. The default
demo uses 2,000 pixels for GLS-MHT-B model identification; remove this option to
run all sample pixels.
Similarly, `--max-asc-points` and `--max-desc-points` in Stage 1 limit the
default demo to a fast subset. Remove these options to run the full sample.
The default demo uses a fixed `--max-edge 150` m because edge-length diagnostics
are unstable on small spatial subsets. For the full dataset, omit `--max-edge`
to use the automatic edge-threshold diagnostic.

## Create the sample subset from full local data

This step is only needed by the authors before archiving the sample data:

```bash
python scripts/00_prepare_sample_data.py ^
  --asc-src "D:\path\to\ASC\csv_output_1" ^
  --desc-src "D:\path\to\DESC\csv_output_1" ^
  --outdir data/roi_sample ^
  --date-stride 6 ^
  --xmin 400000 --xmax 460000 ^
  --ymin 4228000 --ymax 4244000
```

## Notes on full-study reproducibility

The full paper used the same processing sequence but with the complete Sentinel-1
time axis and full valid-pixel set. Large intermediate files and full-resolution
outputs are not included in the compact package because of data volume, but the
cleaned scripts and sample data reproduce the computational workflow and tabular
output formats used in the manuscript.
