import torch
import torch.nn.functional as F
from kan import KAN
from mascon_cubes.config import (
    DEVICE,
    KAN_WIDTH,
    KAN_GRID,
    KAN_K,
    KAN_SEED,
    TOTAL_MASS,
    EPS,
)


class KANDensityField(torch.nn.Module):
    def __init__(
        self,
        width=KAN_WIDTH,
        grid=KAN_GRID,
        k=KAN_K,
        seed=KAN_SEED,
        device=DEVICE,
    ):
        super().__init__()
        self.kan = KAN(width=width, grid=grid, k=k, seed=seed, device=device)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        raw = self.kan(xy)
        rho = F.softplus(raw)
        return rho


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_mascon_masses(
    density_model: torch.nn.Module,
    mascon_centers: torch.Tensor,
    cell_area: float,
    total_mass: float = TOTAL_MASS,
    eps: float = EPS,
):
    density = density_model(mascon_centers).squeeze(1)
    masses_raw = density * cell_area
    masses = total_mass * masses_raw / masses_raw.sum().clamp_min(eps)
    return density, masses