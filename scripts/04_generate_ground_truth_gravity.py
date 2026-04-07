import torch
import numpy as np

from mascon_cubes.config import DEVICE, SAMPLED_POINTS_CSV, TRUTH_MASCONS_CSV, TRUE_MEASUREMENTS_CSV
from mascon_cubes.io import load_csv, save_csv
from mascon_cubes.gravity import gravity_from_mascons_torch


def main():
    pts_np = load_csv(SAMPLED_POINTS_CSV)
    truth_np = load_csv(TRUTH_MASCONS_CSV)

    obs_points = torch.tensor(pts_np[:, 0:2], dtype=torch.float32, device=DEVICE)
    src_centers = torch.tensor(truth_np[:, 1:3], dtype=torch.float32, device=DEVICE)
    src_masses = torch.tensor(truth_np[:, 5], dtype=torch.float32, device=DEVICE)

    g_true = gravity_from_mascons_torch(
        obs_points=obs_points,
        src_points=src_centers,
        masses=src_masses,
    )

    g_norm = torch.linalg.norm(g_true, dim=1, keepdim=True)

    data = torch.cat([
        obs_points,
        g_true,
        g_norm,
    ], dim=1).cpu().numpy()

    save_csv(
        TRUE_MEASUREMENTS_CSV,
        "x,y,gx_true,gy_true,g_norm_true",
        data,
    )

    print("Generated gravity measurements shape:", data.shape)


if __name__ == "__main__":
    main()