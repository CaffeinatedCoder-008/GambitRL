from environment.state import GameState,Phase
from environment.map_generator import generate_map
from environment.mechanics import resolve_wave,start_next_wave
from agents.baseline import *
from agents.scripted import *
import numpy as np

seed =44
routes,obstacles = generate_map(seed = seed)
EVAL_START_SEED = 10_000_000


def run_episode(shield_class, intruder_class, seed):
    game = GameState(routes, obstacles, seed=seed)
    shield = shield_class(game, seed)
    intruder = intruder_class(seed+1000)

    result = None
    for _ in range(1000):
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

def evaluate(shield_class, intruder_class, start_seed,episodes=200):
    results = [
        run_episode(shield_class, intruder_class,seed)
        for seed in range(start_seed,start_seed+episodes)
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

def print_matrix(episodes=200):
    print("Shield".ljust(10), *[name.ljust(10) for name in ALL_INTRUDERS])

    for shield_name, shield_class in ALL_BASELINES.items():
        row = [shield_name.ljust(10)]
        for intruder_name, intruder_class in ALL_INTRUDERS.items():
            stats = evaluate(shield_class, intruder_class, EVAL_START_SEED,episodes)
            row.append(f"{stats['win_rate'] * 100:.1f}%".ljust(10))
        print(*row)

if __name__ == "__main__":
    print_matrix()
