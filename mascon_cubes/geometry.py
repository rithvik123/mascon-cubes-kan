import torch
from mascon_cubes.config import GRID_HALF_SIZE, N_GRID_SIDE, BODY_RADIUS, DEVICE, EPS


def build_background_square_grid(
    half_size: float = GRID_HALF_SIZE,
    n_side: int = N_GRID_SIDE,
    device=DEVICE,
):
    h = (2.0 * half_size) / n_side
    coords = torch.linspace(-half_size + h / 2, half_size - h / 2, n_side, device=device)
    X, Y = torch.meshgrid(coords, coords, indexing="xy")
    centers = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    cell_area = h * h
    return centers, cell_area


def mask_inside_circle(
    centers: torch.Tensor,
    radius: float = BODY_RADIUS,
):
    r = torch.linalg.norm(centers, dim=1)
    mask = r <= (radius + EPS)
    return mask


def build_circle_discretization(
    half_size: float = GRID_HALF_SIZE,
    n_side: int = N_GRID_SIDE,
    radius: float = BODY_RADIUS,
    device=DEVICE,
):
    centers, cell_area = build_background_square_grid(
        half_size=half_size,
        n_side=n_side,
        device=device,
    )
    mask = mask_inside_circle(centers, radius=radius)
    active_centers = centers[mask]
    return active_centers, cell_area, mask