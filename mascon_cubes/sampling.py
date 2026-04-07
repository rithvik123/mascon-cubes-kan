import math
import torch
from mascon_cubes.config import OBS_R_MAX, BODY_RADIUS, DEVICE


@torch.no_grad()
def sample_points_in_disk(
    n_points: int,
    r_max: float = OBS_R_MAX,
    device=DEVICE,
):
    theta = 2.0 * math.pi * torch.rand(n_points, device=device)
    u = torch.rand(n_points, device=device)
    r = r_max * torch.sqrt(u)

    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    return torch.stack([x, y], dim=1)


@torch.no_grad()
def sample_points_in_annulus_outside_circle(
    n_points: int,
    r_inner: float = BODY_RADIUS,
    r_outer: float = OBS_R_MAX,
    device=DEVICE,
):
    theta = 2.0 * math.pi * torch.rand(n_points, device=device)
    u = torch.rand(n_points, device=device)

    # uniform in area between r_inner and r_outer
    r = torch.sqrt((r_outer**2 - r_inner**2) * u + r_inner**2)

    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    return torch.stack([x, y], dim=1)


@torch.no_grad()
def sample_observation_points(
    n_points: int,
    region: str,
    device=DEVICE,
):
    if region == "disk":
        return sample_points_in_disk(n_points=n_points, device=device)
    elif region == "annulus":
        return sample_points_in_annulus_outside_circle(n_points=n_points, device=device)
    else:
        raise ValueError("region must be 'disk' or 'annulus'")