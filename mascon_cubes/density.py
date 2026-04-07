import torch
from mascon_cubes.config import TOTAL_MASS, EPS


def sigma_true_torch(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, [0]]
    y = xy[:, [1]]
    return 1.0 + x**2 + y**2


def normalize_masses(
    masses_raw: torch.Tensor,
    total_mass: float = TOTAL_MASS,
    eps: float = EPS,
) -> torch.Tensor:
    return total_mass * masses_raw / masses_raw.sum().clamp_min(eps)


def build_truth_masses_from_centers(
    centers: torch.Tensor,
    cell_area: float,
    total_mass: float = TOTAL_MASS,
):
    density_raw = sigma_true_torch(centers).squeeze(1)
    masses_raw = density_raw * cell_area
    masses_norm = normalize_masses(masses_raw, total_mass=total_mass)
    return density_raw, masses_raw, masses_norm