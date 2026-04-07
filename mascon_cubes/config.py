from pathlib import Path
import torch

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
SAMPLED_POINTS_DIR = DATA_DIR / "sampled_points"
DISCRETIZATION_DIR = DATA_DIR / "discretization"
TRUTH_DIR = DATA_DIR / "truth"
PREDICTIONS_DIR = DATA_DIR / "predictions"

OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

for folder in [
    DATA_DIR,
    SAMPLED_POINTS_DIR,
    DISCRETIZATION_DIR,
    TRUTH_DIR,
    PREDICTIONS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    MODELS_DIR,
    REPORTS_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Files
# ------------------------------------------------------------
SAMPLED_POINTS_CSV = SAMPLED_POINTS_DIR / "sampled_points.csv"
DISCRETIZATION_CSV = DISCRETIZATION_DIR / "circle_active_mascons.csv"
TRUTH_MASCONS_CSV = TRUTH_DIR / "truth_mascons.csv"
TRUE_MEASUREMENTS_CSV = TRUTH_DIR / "true_measurements.csv"

PREDICTED_MASCONS_CSV = PREDICTIONS_DIR / "predicted_mascons.csv"
MODEL_STATE_PATH = MODELS_DIR / "kan_density_model.pt"
TRAINING_HISTORY_CSV = REPORTS_DIR / "training_history.csv"
DENSITY_COMPARISON_CSV = REPORTS_DIR / "density_comparison.csv"

DENSITY_COMPARISON_PNG = PLOTS_DIR / "true_vs_pred_density.png"
RELATIVE_ERROR_PNG = PLOTS_DIR / "relative_percentage_error.png"
TRAINING_CURVE_PNG = PLOTS_DIR / "training_curve.png"
KAN_ARCHITECTURE_PNG = PLOTS_DIR / "kan_final_architecture.png"

# ------------------------------------------------------------
# Device
# ------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# Physics / geometry
# ------------------------------------------------------------
G_CONST = 1.0
TOTAL_MASS = 1.0

# Body is a circle of radius 0.5 centered at origin
BODY_RADIUS = 0.5

# Background square grid for discretization is [-0.5, 0.5] x [-0.5, 0.5]
GRID_HALF_SIZE = 0.5
N_GRID_SIDE = 100   # 100 x 100 candidate cells before masking

# ------------------------------------------------------------
# Observation sampling
# ------------------------------------------------------------
OBS_REGION = "annulus"       # "disk" or "annulus"
N_OBS_POINTS = 20000
OBS_R_MAX = 1.0

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
TRAIN_STEPS = 1000
BATCH_SIZE = 1000
LR = 1e-3
PRINT_EVERY = 20
TEST_EVERY = 50
TRAIN_FRACTION = 0.8
RANDOM_SEED = 1

# Internal chunking for gravity evaluation
OBS_CHUNK = 250

# ------------------------------------------------------------
# KAN
# ------------------------------------------------------------
KAN_WIDTH = [2, 15, 15, 1]
KAN_GRID = 6
KAN_K = 3
KAN_SEED = 1

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
PLOT_GRID_N = 200
EPS = 1e-12