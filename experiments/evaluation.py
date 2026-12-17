"""Play Shields against scripted Intruders and measure the win rate.

    python -m experiments.evaluation        baselines x all Intruders -> results/baselines.csv
"""

import csv

import numpy as np

from config import EVAL_SEED_START, INTRUDER_SEED_OFFSET, RESULTS_DIR, load_map
from environment.state import GameState, Phase
from environment.mechanics import resolve_wave, start_next_wave
from agents.baselines import ALL_BASELINES
from agents.scripted import ALL_INTRUDERS

routes, obstacles = load_map()


def run_episode(shield_class, intruder_class, seed):
    """Play one full game and report what happened."""
    game = GameState(routes, obstacles, seed=seed)
    shield = shield_class(game, seed)
    intruder = intruder_class(seed + INTRUDER_SEED_OFFSET)

    result = None
    for _ in range(1000):                          # safety net against infinite loops
        if game.phase == Phase.SHIELD_DEPLOYMENT:
            shield.play_turn(game)

        elif game.phase == Phase.INTRUDER_DEPLOYMENT:
            intruder.act(game)

        elif game.phase == Phase.WAVE_RESOLUTION:
            resolve_wave(game, game.rng)
            intruder.damage_by_route = list(game.base_damage_by_route)

        elif game.phase == Phase.EPISODE_STATUS:
            success, message = start_next_wave(game)
            if not success:
                result = message
                break
    else:
        raise RuntimeError("Episode did not finish")

    return {
        "shield_won": result == "Shield wins",
        "base_health": game.base_health,
        "coins_spent": game.initial_shield_budget - game.shield_budget,
    }


def evaluate(shield_class, intruder_class, start_seed=EVAL_SEED_START, episodes=300):
    """Play `episodes` games on seeds start_seed ... start_seed+episodes-1."""
    results = [
        run_episode(shield_class, intruder_class, seed)
        for seed in range(start_seed, start_seed + episodes)
    ]

    wins = [r for r in results if r["shield_won"]]
    win_rate = len(wins) / episodes
    std_error = (win_rate * (1 - win_rate) / episodes) ** 0.5
    avg_health = float(np.mean([r["base_health"] for r in results]))
    coins_per_win = float(np.mean([r["coins_spent"] for r in wins])) if wins else None

    return {
        "win_rate": win_rate,
        "std_error": std_error,
        "avg_base_health": avg_health,
        "coins_per_win": coins_per_win,
    }


def baseline_matrix(episodes=300, start_seed=EVAL_SEED_START):
    """Every baseline Shield against every scripted Intruder, as a list of rows."""
    rows = []
    for shield_name, shield_class in ALL_BASELINES.items():
        for intruder_name, intruder_class in ALL_INTRUDERS.items():
            stats = evaluate(shield_class, intruder_class, start_seed, episodes)
            rows.append({"shield": shield_name, "intruder": intruder_name,
                         "episodes": episodes, **stats})
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_matrix(rows):
    intruders = list(ALL_INTRUDERS)
    print("Shield".ljust(10), *[name.ljust(10) for name in intruders])
    for shield_name in ALL_BASELINES:
        cells = {r["intruder"]: r["win_rate"] for r in rows if r["shield"] == shield_name}
        print(shield_name.ljust(10), *[f"{cells[n] * 100:.1f}%".ljust(10) for n in intruders])


if __name__ == "__main__":
    rows = baseline_matrix()
    print_matrix(rows)
    write_csv(rows, RESULTS_DIR / "baselines.csv")
    print("saved results/baselines.csv")
