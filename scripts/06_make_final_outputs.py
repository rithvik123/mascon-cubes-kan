import torch

from mascon_cubes.config import DEVICE, MODEL_STATE_PATH
from mascon_cubes.kan_model import KANDensityField
from mascon_cubes.io import load_csv
from mascon_cubes.config import TRAINING_HISTORY_CSV
from mascon_cubes.plotting import (
    plot_training_curves,
    save_density_comparison_and_error,
    save_kan_architecture,
)


def main():
    model = KANDensityField(device=DEVICE).to(DEVICE)
    state_dict = torch.load(MODEL_STATE_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    history = load_csv(TRAINING_HISTORY_CSV)

    plot_training_curves(history)
    save_density_comparison_and_error(model)
    save_kan_architecture(model, beta=10.0)


if __name__ == "__main__":
    main()