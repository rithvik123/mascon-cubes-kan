import torch
from mascon_cubes.config import EPS


def compute_scale_factor(g_true: torch.Tensor, g_pred: torch.Tensor, eps: float = EPS):
    numerator = torch.sum(g_true * g_pred)
    denominator = torch.sum(g_pred * g_pred).clamp_min(eps)
    c = numerator / denominator
    return c


def scaled_l1_loss(g_true: torch.Tensor, g_pred: torch.Tensor):
    c = compute_scale_factor(g_true, g_pred)
    loss = torch.mean(torch.sum(torch.abs(g_true - c * g_pred), dim=1))
    return loss, c


def scaled_rmse(g_true: torch.Tensor, g_pred: torch.Tensor):
    c = compute_scale_factor(g_true, g_pred)
    rmse = torch.sqrt(torch.mean((g_true - c * g_pred) ** 2))
    return rmse, c