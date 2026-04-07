import torch
from mascon_cubes.config import G_CONST, OBS_CHUNK, EPS


def gravity_from_mascons_torch(
    obs_points: torch.Tensor,
    src_points: torch.Tensor,
    masses: torch.Tensor,
    G: float = G_CONST,
    obs_chunk: int = OBS_CHUNK,
    eps: float = EPS,
):
    M = obs_points.shape[0]
    g_out = []

    for start in range(0, M, obs_chunk):
        end = min(start + obs_chunk, M)
        obs = obs_points[start:end]

        diff = obs[:, None, :] - src_points[None, :, :]
        dist = torch.linalg.norm(diff, dim=2).clamp_min(eps)

        kernel = diff / (dist[:, :, None] ** 3)
        g_chunk = -G * torch.sum(kernel * masses[None, :, None], dim=1)
        g_out.append(g_chunk)

    return torch.cat(g_out, dim=0)