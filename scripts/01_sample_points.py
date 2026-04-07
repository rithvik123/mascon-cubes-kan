import torch
import numpy as np

from mascon_cubes.config import DEVICE, OBS_REGION, N_OBS_POINTS, SAMPLED_POINTS_CSV
from mascon_cubes.sampling import sample_observation_points
from mascon_cubes.io import save_csv


def main():
    pts = sample_observation_points(
        n_points=N_OBS_POINTS,
        region=OBS_REGION,
        device=DEVICE,
    )

    data = pts.cpu().numpy()
    save_csv(SAMPLED_POINTS_CSV, "x,y", data)

    print("Sampled points shape:", data.shape)


if __name__ == "__main__":
    main()