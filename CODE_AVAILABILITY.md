# Code availability

This package provides the cleaned scripts required to reproduce the main
computational workflow on a compact sample dataset:

1. ascending/descending LOS spatial matching;
2. joint vertical/east-west inversion;
3. PCA-based weighted K-means++ clustering;
4. pixel-wise GLS-MHT-B model identification;
5. BY-FDR summary.

The public sample data contain a continuous ROI with approximately 142,000
ascending-track points and 142,000 descending-track points on a thinned temporal
axis. The default demo uses a smaller random subset for speed. The full
manuscript results were generated with the complete Sentinel-1 time axis and all
valid pixels. The package outputs CSV data products and summary tables.

Large intermediate products and full-resolution outputs are not included because
of file size, but they are available from the corresponding author upon
reasonable request.
