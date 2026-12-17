"""Draw the learning curve from the saved curve files.

    python -m experiments.plots            (add --show to open the window)

Reads every results/curves/*.json, so training in several batches (seeds 0-4, 5-29, ...)
is combined automatically. Baseline lines come from results/baselines.csv if it exists.
"""

import argparse
import csv
import json

import numpy as np

from config import CURVES_DIR, FIGURES_DIR, RESULTS_DIR
from agents.scripted import TRAINING_INTRUDERS


def moving_average(values, window):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def load_curves():
    """Return (curves, report_every) combined from every file in results/curves/."""
    curves, report_every = [], None
    for path in sorted(CURVES_DIR.glob("*.json")):
        with open(path) as f:
            data = json.load(f)
        if report_every not in (None, data["report_every"]):
            raise ValueError(f"{path.name} uses a different report_every")
        report_every = data["report_every"]
        curves.extend(data["curves"])
    if not curves:
        raise FileNotFoundError("No curve files in results/curves/")
    return curves, report_every


def baseline_averages():
    """Each baseline's mean win rate over the training Intruders, from baselines.csv."""
    path = RESULTS_DIR / "baselines.csv"
    if not path.exists():
        return {}
    training_names = {cls.name for cls in TRAINING_INTRUDERS}
    rates = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["intruder"] in training_names:
                rates.setdefault(row["shield"], []).append(float(row["win_rate"]))
    return {name: float(np.mean(values)) for name, values in rates.items()}


def plot_curves(curves, report_every, baselines=None, window=5, filename=None, show=False):
    import matplotlib.pyplot as plt

    curves = np.array(curves)                       # shape: (seeds, checkpoints)
    smooth = np.array([moving_average(c, window) for c in curves])
    x = (np.arange(smooth.shape[1]) + window) * report_every / 1000   # thousands of episodes

    mean = smooth.mean(axis=0)
    low, high = smooth.min(axis=0), smooth.max(axis=0)

    plt.figure(figsize=(8, 5))
    plt.fill_between(x, low, high, alpha=0.25, label="min-max over seeds")
    plt.plot(x, mean, linewidth=2, label=f"learned Shield (mean of {len(curves)} seeds)")

    for name, value in (baselines or {}).items():
        plt.axhline(value, linestyle="--", linewidth=1, label=f"{name} baseline ({value:.1%})")

    plt.xlabel("Training episodes (thousands)")
    plt.ylabel("Win rate vs training Intruders")
    plt.title(f"Learning curve ({window}-point moving average)")
    plt.ylim(0, 1)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    filename = filename or FIGURES_DIR / "learning_curve.png"
    filename.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(filename, dpi=150)          # save BEFORE show, or the image is blank
    if show:
        plt.show()
    plt.close()
    return filename


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    curves, report_every = load_curves()
    path = plot_curves(curves, report_every, baseline_averages(), show=args.show)
    print(f"{len(curves)} curves -> {path}")
