import torch
import numpy as np

from mascon_cubes.config import DEVICE, DISCRETIZATION_CSV
from mascon_cubes.geometry import build_circle_discretization
from mascon_cubes.io import save_csv


def main():
    centers, cell_area, _ = build_circle_discretization(device=DEVICE)

    mascon_id = torch.arange(centers.shape[0], device=DEVICE).float().unsqueeze(1)
    cell_area_col = torch.full((centers.shape[0], 1), float(cell_area), device=DEVICE)

    data = torch.cat([mascon_id, centers, cell_area_col], dim=1).cpu().numpy()

    save_csv(DISCRETIZATION_CSV, "mascon_id,x,y,cell_area", data)

    print("Active mascon count:", centers.shape[0])
    print("Cell area:", cell_area)


if __name__ == "__main__":
    main()