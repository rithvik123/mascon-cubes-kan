import math
import numpy as np
import torch

from mascon_cubes.config import (
    DEVICE,
    TOTAL_MASS,
    TRAIN_FRACTION,
    RANDOM_SEED,
    TRAIN_STEPS,
    BATCH_SIZE,
    LR,
    PRINT_EVERY,
    TEST_EVERY,
)
from mascon_cubes.kan_model import KANDensityField, count_parameters, predict_mascon_masses
from mascon_cubes.gravity import gravity_from_mascons_torch
from mascon_cubes.losses import scaled_l1_loss, scaled_rmse


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    obs_points: torch.Tensor,
    g_true: torch.Tensor,
    src_centers: torch.Tensor,
    cell_area: float,
    total_mass: float = TOTAL_MASS,
):
    model.eval()
    _, pred_masses = predict_mascon_masses(
        density_model=model,
        mascon_centers=src_centers,
        cell_area=cell_area,
        total_mass=total_mass,
    )
    g_pred = gravity_from_mascons_torch(
        obs_points=obs_points,
        src_points=src_centers,
        masses=pred_masses,
    )
    loss, c = scaled_l1_loss(g_true, g_pred)
    rmse, _ = scaled_rmse(g_true, g_pred)
    return {
        "loss": loss.item(),
        "rmse": rmse.item(),
        "scale": c.item(),
    }


def train_kan_from_measurements(
    obs_points: torch.Tensor,
    g_true: torch.Tensor,
    src_centers: torch.Tensor,
    cell_area: float,
    train_steps: int = TRAIN_STEPS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    n_total = obs_points.shape[0]
    n_train = int(TRAIN_FRACTION * n_total)

    perm = torch.randperm(n_total, device=obs_points.device)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    train_obs = obs_points[train_idx]
    train_g = g_true[train_idx]

    test_obs = obs_points[test_idx]
    test_g = g_true[test_idx]

    model = KANDensityField(device=DEVICE).to(DEVICE)
    print("Trainable parameter count:", count_parameters(model))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history_rows = []

    center_samples = src_centers.detach()

    for step in range(1, train_steps + 1):
        model.train()
        optimizer.zero_grad()

        if step <= 100 and step % 10 == 0:
            model.kan.update_grid_from_samples(center_samples)

        batch_perm = torch.randperm(train_obs.shape[0], device=train_obs.device)[:batch_size]
        batch_obs = train_obs[batch_perm]
        batch_g = train_g[batch_perm]

        _, pred_masses = predict_mascon_masses(
            density_model=model,
            mascon_centers=src_centers,
            cell_area=cell_area,
            total_mass=TOTAL_MASS,
        )

        g_pred = gravity_from_mascons_torch(
            obs_points=batch_obs,
            src_points=src_centers,
            masses=pred_masses,
        )

        loss, c = scaled_l1_loss(batch_g, g_pred)
        loss.backward()
        optimizer.step()

        test_loss = math.nan
        test_rmse = math.nan

        if step % TEST_EVERY == 0 or step == 1:
            metrics = evaluate_model(
                model=model,
                obs_points=test_obs,
                g_true=test_g,
                src_centers=src_centers,
                cell_area=cell_area,
                total_mass=TOTAL_MASS,
            )
            test_loss = metrics["loss"]
            test_rmse = metrics["rmse"]

        history_rows.append([step, loss.item(), test_loss, test_rmse, c.item()])

        if step % PRINT_EVERY == 0 or step == 1:
            msg = (
                f"step {step:4d} | "
                f"train_loss = {loss.item():.6e} | "
                f"scale c = {c.item():.6e}"
            )
            if not math.isnan(test_loss):
                msg += (
                    f" | test_loss = {test_loss:.6e}"
                    f" | test_rmse = {test_rmse:.6e}"
                )
            print(msg)

    return model, np.array(history_rows, dtype=float)