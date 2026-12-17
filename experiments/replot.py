import pickle
from collections import Counter

from environment.map_generator import generate_map
from environment.state import GameState
from experiments.evaluate_shield import load_shield

SEEDS = [0, 1, 2, 3, 4]
MAP_SEED = 44
GAME_SEEDS = range(10)          # repeat each agent on 10 games to check its plan is stable

routes, obstacles = generate_map(MAP_SEED)


def wave_one_layout(shield_class, agent_seed, game_seed):
    """Play only the Shield's first turn and return what it built."""
    game = GameState(routes, obstacles, seed=game_seed)     # fresh game every time
    shield = shield_class(game, agent_seed)
    shield.play_turn(game)

    towers = tuple(sorted((t.name, t.position) for t in game.towers))
    return towers, game.shield_wave_spending, shield.agent.slot_routes


def describe(towers, slot_routes):
    parts = []
    covered = set()
    for name, cell in towers:
        cell_routes = slot_routes[cell]
        covered |= cell_routes
        parts.append(f"{name} {cell} routes {sorted(cell_routes)}")
    uncovered = sorted(set(range(len(routes))) - covered)
    return parts, uncovered


if __name__ == "__main__":
    for seed in SEEDS:
        with open(f"shield_q_seed{seed}.pkl", "rb") as f:
            q_table = pickle.load(f)
        shield_class = load_shield(q_table)

        results = [wave_one_layout(shield_class, seed, g) for g in GAME_SEEDS]
        counts = Counter(towers for towers, _, _ in results)
        layout, times = counts.most_common(1)[0]

        spent = next(s for towers, s, _ in results if towers == layout)
        slot_routes = results[0][2]
        parts, uncovered = describe(layout, slot_routes)

        print(f"Agent {seed + 1}  (same layout in {times}/{len(results)} games, spent {spent})")
        for part in parts:
            print("   ", part)
        print("    routes with NO tower covering them:", uncovered if uncovered else "none")
        if len(counts) > 1:
            print("    other layouts seen:", len(counts) - 1)
        print()