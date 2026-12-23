# waam-paper3-inverse-optimisation

Code and results for: forward-inverse surrogate modelling and bounded optimisation for single-bead WAAM.

The data are in the companion repository **WAAM-Datasets** ([DATASET DOI]). This repository holds only Paper 3's code and outputs.

## Reproduce
1. Download the WAAM-Datasets release and copy `data/processed_316LSi_tiered.csv` and `data/processed_ER70S6_tiered.csv` into a `data/` folder here.
2. `pip install -r requirements.txt`
3. `python code/paper3_framework.py` (run from the repository root)

Outputs are written to `results/`: forward comparison, inverse recovery, optimisation errors and figures (this script takes several minutes).

## Status
Prepared for release; no DOI yet. Raw Keyence profilometry files and power-source logs are not available. No licence has been chosen: add a LICENSE file before release (data and code may use different licences).
