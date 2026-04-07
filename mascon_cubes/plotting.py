import numpy as np
import matplotlib.pyplot as plt
import torch

from mascon_cubes.config import (
    DEVICE,
    GRID_HALF_SIZE,
    BODY_RADIUS,
    TOTAL_MASS,
    PLOT_GRID_N,
    EPS,
    DENSITY_COMPARISON_CSV,
    DENSITY_COMPARISON_PNG,
    RELATIVE_ERROR_PNG,
    TRAINING_CURVE_PNG,
    KAN_ARCHITECTURE_PNG,
)
from mascon_cubes.density import sigma_true_torch
from mascon_cubes.io import save_csv


@torch.no_grad()
def evaluate_density_on_plot_grid(
    model: torch.nn.Module,
    n_plot: int = PLOT_GRID_N,
    device=DEVICE,
):
    x = torch.linspace(-GRID_HALF_SIZE, GRID_HALF_SIZE, n_plot, device=device)
    y = torch.linspace(-GRID_HALF_SIZE, GRID_HALF_SIZE, n_plot, device=device)
    X, Y = torch.meshgrid(x, y, indexing="xy")
    XY = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    mask = torch.linalg.norm(XY, dim=1) <= (BODY_RADIUS + EPS)

    rho_true_raw = sigma_true_torch(XY).squeeze(1)
    rho_pred_raw = model(XY).squeeze(1)

    area_element = (2.0 * GRID_HALF_SIZE / n_plot) ** 2

    true_mass_raw = rho_true_raw[mask] * area_element
    pred_mass_raw = rho_pred_raw[mask] * area_element

    true_mass_norm = TOTAL_MASS * true_mass_raw / true_mass_raw.sum().clamp_min(EPS)
    pred_mass_norm = TOTAL_MASS * pred_mass_raw / pred_mass_raw.sum().clamp_min(EPS)

    rho_true_norm = torch.full_like(rho_true_raw, torch.nan)
    rho_pred_norm = torch.full_like(rho_pred_raw, torch.nan)

    rho_true_norm[mask] = true_mass_norm / area_element
    rho_pred_norm[mask] = pred_mass_norm / area_element

    rel_pct_error = torch.full_like(rho_true_raw, torch.nan)
    rel_pct_error[mask] = 100.0 * (rho_pred_norm[mask] - rho_true_norm[mask]) / (
        rho_true_norm[mask].abs() + EPS
    )

    return (
        X.cpu().numpy(),
        Y.cpu().numpy(),
        rho_true_norm.reshape(n_plot, n_plot).cpu().numpy(),
        rho_pred_norm.reshape(n_plot, n_plot).cpu().numpy(),
        rel_pct_error.reshape(n_plot, n_plot).cpu().numpy(),
    )


@torch.no_grad()
def save_density_comparison_and_error(model: torch.nn.Module):
    X, Y, rho_true, rho_pred, rel_pct = evaluate_density_on_plot_grid(model)

    # Save CSV
    csv_data = np.column_stack([
        X.reshape(-1),
        Y.reshape(-1),
        rho_true.reshape(-1),
        rho_pred.reshape(-1),
        rel_pct.reshape(-1),
    ])
    save_csv(
        DENSITY_COMPARISON_CSV,
        "x,y,true_normalized_density,predicted_normalized_density,relative_percentage_error",
        csv_data,
    )

    extent = [-GRID_HALF_SIZE, GRID_HALF_SIZE, -GRID_HALF_SIZE, GRID_HALF_SIZE]

    # Same color scale for true and predicted
    combined = np.array([rho_true, rho_pred])
    vmin = np.nanmin(combined)
    vmax = np.nanmax(combined)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    im0 = axs[0].imshow(
        rho_true.T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )
    axs[0].set_title("True normalized density")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")
    plt.colorbar(im0, ax=axs[0])

    im1 = axs[1].imshow(
        rho_pred.T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )
    axs[1].set_title("Predicted normalized density")
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("y")
    plt.colorbar(im1, ax=axs[1])

    plt.tight_layout()
    plt.savefig(DENSITY_COMPARISON_PNG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {DENSITY_COMPARISON_PNG}")

    # Relative percentage error plot
    emax = np.nanmax(np.abs(rel_pct))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(
        rel_pct.T,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="coolwarm",
        vmin=-emax,
        vmax=emax,
    )
    plt.title("Relative percentage error (%)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(RELATIVE_ERROR_PNG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {RELATIVE_ERROR_PNG}")


def plot_training_curves(history_array: np.ndarray):
    steps = history_array[:, 0]
    train_loss = history_array[:, 1]
    test_loss = history_array[:, 2]
    test_rmse = history_array[:, 3]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_loss, label="train loss")

    mask_test = np.isfinite(test_loss)
    if np.any(mask_test):
        plt.plot(steps[mask_test], test_loss[mask_test], "o-", label="test loss")

    plt.yscale("log")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(TRAINING_CURVE_PNG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {TRAINING_CURVE_PNG}")

    if np.any(np.isfinite(test_rmse)):
        plt.figure(figsize=(8, 5))
        mask_rmse = np.isfinite(test_rmse)
        plt.plot(steps[mask_rmse], test_rmse[mask_rmse], "o-", label="test RMSE")
        plt.yscale("log")
        plt.xlabel("step")
        plt.ylabel("RMSE")
        plt.legend()
        plt.tight_layout()
        rmse_path = TRAINING_CURVE_PNG.parent / "rmse_curve.png"
        plt.savefig(rmse_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {rmse_path}")


def save_kan_architecture(model, beta: float = 10.0):
    plt.figure(figsize=(12, 8))
    model.kan.plot(beta=beta, metric="backward")
    plt.savefig(KAN_ARCHITECTURE_PNG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {KAN_ARCHITECTURE_PNG}")