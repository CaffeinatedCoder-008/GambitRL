"""Print what each trained Shield builds in wave 1.

    python -m experiments.layouts     ->  results/layouts.csv
"""

import csv
from collections import Counter

from config import RESULTS_DIR, load_map
from environment.state import GameState
from agents.learned import list_model_seeds, load_q_table, make_learned_shield

GAME_SEEDS = range(10)          # repeat each agent on 10 games to check its plan is stable

routes, obstacles = load_map()


def wave_one_layout(shield_class, agent_seed, game_seed):
    """Play only the Shield's first turn and return what it built."""
    game = GameState(routes, obstacles, seed=game_seed)     # fresh game every time
    shield = shield_class(game, agent_seed)
    shield.play_turn(game)

    towers = tuple(sorted((t.name, t.position) for t in game.towers))
    return towers, game.shield_wave_spending, shield.agent.slot_routes


def towers_per_route(towers, slot_routes):
    counts = [0] * len(routes)
    for _, cell in towers:
        for route_id in slot_routes[cell]:
            counts[route_id] += 1
    return counts


def describe(towers, slot_routes):
    parts = []
    for name, cell in towers:
        parts.append(f"{name} {cell} routes {sorted(slot_routes[cell])}")
    counts = towers_per_route(towers, slot_routes)
    uncovered = [route_id for route_id, n in enumerate(counts) if n == 0]
    return parts, uncovered


if __name__ == "__main__":
    rows = []
    for seed in list_model_seeds():
        shield_class = make_learned_shield(load_q_table(seed))

        results = [wave_one_layout(shield_class, seed, g) for g in GAME_SEEDS]
        counts = Counter(towers for towers, _, _ in results)
        layout, times = counts.most_common(1)[0]

        spent = next(s for towers, s, _ in results if towers == layout)
        slot_routes = results[0][2]
        parts, uncovered = describe(layout, slot_routes)
        per_route = towers_per_route(layout, slot_routes)

        print(f"Agent {seed}  (same layout in {times}/{len(results)} games, spent {spent})")
        for part in parts:
            print("   ", part)
        print("    towers per route:", per_route)
        print("    routes with NO tower covering them:", uncovered if uncovered else "none")
        if len(counts) > 1:
            print("    other layouts seen:", len(counts) - 1)
        print()

        rows.append({
            "agent_seed": seed,
            "layout": "; ".join(f"{name}@{cell[0]},{cell[1]}" for name, cell in layout),
            "towers_per_route": "-".join(map(str, per_route)),
            "wave1_spent": spent,
            "stable_in": f"{times}/{len(results)}",
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "layouts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved results/layouts.csv")
