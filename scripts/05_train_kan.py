import numpy as np
import torch

from mascon_cubes.config import (
    DEVICE,
    TRUTH_MASCONS_CSV,
    TRUE_MEASUREMENTS_CSV,
    MODEL_STATE_PATH,
    PREDICTED_MASCONS_CSV,
    TRAINING_HISTORY_CSV,
)
from mascon_cubes.io import load_csv, save_csv
from mascon_cubes.training import train_kan_from_measurements
from mascon_cubes.kan_model import predict_mascon_masses


def main():
    truth_np = load_csv(TRUTH_MASCONS_CSV)
    meas_np = load_csv(TRUE_MEASUREMENTS_CSV)

    src_centers = torch.tensor(truth_np[:, 1:3], dtype=torch.float32, device=DEVICE)
    cell_area = float(truth_np[0, 6])

    obs_points = torch.tensor(meas_np[:, 0:2], dtype=torch.float32, device=DEVICE)
    g_true = torch.tensor(meas_np[:, 2:4], dtype=torch.float32, device=DEVICE)

    model, history = train_kan_from_measurements(
        obs_points=obs_points,
        g_true=g_true,
        src_centers=src_centers,
        cell_area=cell_area,
    )

    torch.save(model.state_dict(), MODEL_STATE_PATH)
    print(f"Saved: {MODEL_STATE_PATH}")

    save_csv(
        TRAINING_HISTORY_CSV,
        "step,train_loss,test_loss,test_rmse,scale_factor",
        history,
    )

    with torch.no_grad():
        model.eval()

        pred_density_raw, pred_masses_norm = predict_mascon_masses(
            density_model=model,
            mascon_centers=src_centers,
            cell_area=cell_area,
        )

        mascon_id = torch.tensor(truth_np[:, 0:1], dtype=torch.float32, device=DEVICE)
        cell_area_col = torch.full((src_centers.shape[0], 1), cell_area, device=DEVICE)

        data = torch.cat([
            mascon_id,
            src_centers,
            pred_density_raw.unsqueeze(1),
            pred_masses_norm.unsqueeze(1),
            cell_area_col,
        ], dim=1).cpu().numpy()

    save_csv(
        PREDICTED_MASCONS_CSV,
        "mascon_id,x,y,pred_density_raw,pred_mass_normalized,cell_area",
        data,
    )


if __name__ == "__main__":
    main()