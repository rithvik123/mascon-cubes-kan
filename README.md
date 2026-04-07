# Mascon Cubes Repo

A simple stage-wise pipeline for 2D gravity inversion using KANs.

## Folder structure

- `scripts/01_sample_points.py` — sample observation points
- `scripts/02_build_discretization.py` — build active mascon grid
- `scripts/03_assign_density_and_normalize.py` — assign truth density and normalize mass
- `scripts/04_generate_ground_truth_gravity.py` — generate gravity data
- `scripts/05_train_kan.py` — train the KAN model
- `scripts/06_make_final_outputs.py` — save final plots and CSVs

## Installation

Create and activate a virtual environment, then run:

```bash
pip install -r requirements.txt