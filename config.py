from pathlib import Path

from environment.map_generator import generate_map

# --- folders (absolute, so scripts work from any working directory) -------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"            # trained Q-tables (*.pkl, not in git)
RESULTS_DIR = PROJECT_ROOT / "results"          # CSVs, curves and figures (in git)
CURVES_DIR = RESULTS_DIR / "curves"
FIGURES_DIR = RESULTS_DIR / "figures"
POPULATION_DIR = PROJECT_ROOT/"population"
INTRUDERS_DIR = POPULATION_DIR/"Intruders"
SHIELDS_DIR = POPULATION_DIR/"Shields"

# --- the map every agent is trained and tested on -------------------------------
MAP_SEED = 44

# --- random seeds ----------------------------------------------------------------
# Training game number n for training seed s is  s * TRAIN_SEED_STRIDE + n.
# Evaluation games start at EVAL_SEED_START, which must stay above every training seed.
TRAIN_SEED_STRIDE = 1_000_000
EVAL_SEED_START = 100_000_000
# The Intruder in each game gets (game seed + offset), so it never shares a random
# stream with the Shield or the game itself.
INTRUDER_SEED_OFFSET = 10_000


def load_map():
    """Return (routes, obstacles) for the project map."""
    return generate_map(MAP_SEED)
