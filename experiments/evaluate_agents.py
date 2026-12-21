"""Test every trained Shield in models/ against every scripted Intruder.

    python -m experiments.evaluate_agents   ->  results/agents.csv

Greedy play (epsilon = 0), no learning, on games the agents never trained on.
"""

import pandas as pd

from config import EVAL_SEED_START, RESULTS_DIR
from agents.learned import list_model_seeds, load_q_table, make_learned_shield
from agents.scripted import ALL_INTRUDERS
from experiments.evaluation import evaluate

EPISODES = 1000


def evaluate_agents(episodes=EPISODES, start_seed=EVAL_SEED_START):
    rows = []
    for seed in list_model_seeds():
        shield_class = make_learned_shield(load_q_table(seed))
        row = {"agent_seed": seed}
        for name, intruder_class in ALL_INTRUDERS.items():
            row[name] = evaluate(shield_class, intruder_class, start_seed, episodes)["win_rate"]
        rows.append(row)
        print(f"agent {seed} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = evaluate_agents()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "agents.csv", index=False)

    intruders = list(ALL_INTRUDERS)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print("mean over agents:", df[intruders].mean().round(3).to_dict())
    print("std  over agents:", df[intruders].std().round(3).to_dict())
    print("saved results/agents.csv")
