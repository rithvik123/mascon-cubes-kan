import torch
import numpy as np

from mascon_cubes.config import DEVICE, DISCRETIZATION_CSV, TRUTH_MASCONS_CSV
from mascon_cubes.io import load_csv, save_csv
from mascon_cubes.density import build_truth_masses_from_centers


def main():
    grid = load_csv(DISCRETIZATION_CSV)

    mascon_id = torch.tensor(grid[:, 0:1], dtype=torch.float32, device=DEVICE)
    centers = torch.tensor(grid[:, 1:3], dtype=torch.float32, device=DEVICE)
    cell_area = float(grid[0, 3])

    density_raw, masses_raw, masses_norm = build_truth_masses_from_centers(
        centers=centers,
        cell_area=cell_area,
    )

    cell_area_col = torch.full((centers.shape[0], 1), cell_area, device=DEVICE)

    data = torch.cat([
        mascon_id,
        centers,
        density_raw.unsqueeze(1),
        masses_raw.unsqueeze(1),
        masses_norm.unsqueeze(1),
        cell_area_col,
    ], dim=1).cpu().numpy()

    save_csv(
        TRUTH_MASCONS_CSV,
        "mascon_id,x,y,density_raw,mass_raw,mass_normalized,cell_area",
        data,
    )

    print("Truth total mass:", masses_norm.sum().item())


if __name__ == "__main__":
    main()