import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import RESULTS_DIR, load_map, MAP_SEED
from environment.entities import Tower
from environment.state import GameState
from agents.shield import ShieldAgent

GAMES_PER_AGENT = 1000
INTRUDERS = ["random", "stack", "spread", "weakest", "adaptive"]

path_layout = RESULTS_DIR/"layouts.csv"
path_agents = RESULTS_DIR/"agents.csv"

df1 = pd.read_csv(path_layout)
df2 = pd.read_csv(path_agents)

sample = df1[df1["agent_seed"] > 4]
sample_win = df2[df2["agent_seed"] > 4]

merged = pd.merge(sample, sample_win, on="agent_seed", validate="one_to_one")
merged = merged.set_index("agent_seed")       

def unpack(layout):
    towers = []
    for piece in layout.split(";"):
        tower_type, cell_text = piece.strip().split("@")
        row, col = cell_text.split(",")
        towers.append((tower_type, int(row), int(col)))
    return towers

rows = []
for seed, layout in zip(sample["agent_seed"], sample["layout"]):
    for tower_type, row, col in unpack(layout):
        rows.append({"agent_seed": seed, "tower": tower_type, "coordinate": (row, col)})
towers = pd.DataFrame(rows)

count = (towers.groupby(["coordinate"]).count())["agent_seed"]


# 1. Wins out of 1000 games, for every Intruder
for name in INTRUDERS:
    wins = (merged[name] * GAMES_PER_AGENT).round().astype(int)
    merged[f"wins_{name}"] = wins

merged["towers"] = merged["layout"].apply(unpack)
merged["n_tanks"] = merged["towers"].apply(lambda t: sum(1 for tower in t if tower[0] == "Tank"))
merged["n_flashes"] = merged["towers"].apply(lambda t: sum(1 for tower in t if tower[0] == "Flash"))


def canonical(tower_list):
    ordered = sorted(tower_list, key=lambda t: (t[1], t[2], t[0]))      # by cell, then type
    return "; ".join(f"{t}@{r},{c}" for t, r, c in ordered)


def label(tower_list):
    ordered = sorted(tower_list, key=lambda t: (t[1], t[2], t[0]))
    return "+".join(f"{t[0]}({r},{c})" for t, r, c in ordered)           # e.g. T(1,2)+T(5,1)


merged["layout_key"] = merged["towers"].apply(canonical)
merged["layout_label"] = merged["towers"].apply(label)

merged[["route0", "route1", "route2"]] = (
    merged["towers_per_route"].str.split("-", expand=True).astype(int)
)

# Check: recount towers per route from the parsed cells and compare with het CSV column
routes, obstacles = load_map()
slot_routes = ShieldAgent(GameState(routes, obstacles)).slot_routes


def recount(tower_list):
    counts = [0, 0, 0]
    for _, r, c in tower_list:
        for route_id in slot_routes[(r, c)]:
            counts[route_id] += 1
    return counts


recounted = merged["towers"].apply(recount)
csv_counts = merged[["route0", "route1", "route2"]].values.tolist()
assert recounted.tolist() == csv_counts, "parsed cells do not match towers_per_route"


def tied_weakest(row):
    counts = [row["route0"], row["route1"], row["route2"]]
    lowest = min(counts)
    return [route_id for route_id, n in enumerate(counts) if n == lowest]


merged["tied_weakest"] = merged.apply(tied_weakest, axis=1).apply(lambda r: ",".join(map(str, r)))
merged["tied_size"] = merged["tied_weakest"].str.count(",") + 1


merged["balanced"] = merged["tied_size"] == 3

# print("distinct layouts:", merged["layout_key"].nunique())
# print("tied-weakest size counts:", merged["tied_size"].value_counts().sort_index().to_dict(),
#       "(expect {1: 1, 2: 10, 3: 19})")
# print("towers-per-route patterns:", merged["towers_per_route"].value_counts().to_dict())
# print("balanced:", int(merged["balanced"].sum()), "of", len(merged))
# print()

placement_counts = (
    merged.groupby("layout_label")
          .agg(agents=("layout_label", "size"),
               tanks=("n_tanks", "first"),
               flashes=("n_flashes", "first"),
               pattern=("towers_per_route", "first"),
               tied_weakest=("tied_weakest", "first"),
               mean_win_rate=("wins_weakest","mean"))
          .sort_values("agents", ascending=False)
)
placement_counts["percent"] = (placement_counts["agents"] / len(merged) * 100).round(1)
placement_counts["mean_win_rate"] = placement_counts["mean_win_rate"]/10


bars = plt.barh(placement_counts.index, placement_counts['agents'],color='red',alpha=0.6)

labels = [f'{c} ({round(p,2)}%)' for c, p in
          zip(placement_counts['agents'], placement_counts['mean_win_rate'])]

plt.bar_label(bars, labels=labels, label_type='edge', padding=3)
plt.title('No. Of Agents Per Layout')
plt.grid(True)
plt.margins(x=0.15)
plt.savefig("weakest_histogram.png", dpi=300, bbox_inches="tight")
plt.show()

cell_usage = np.zeros((7,7),dtype=int)

for tower_list in merged["towers"]:
    for tower_type, row, col in tower_list:
        cell_usage[row, col] += 1


fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(cell_usage, cmap="YlOrRd", interpolation="nearest")

for r in range(7):
    for c in range(7):
        ax.text(
            c, r,
            str(cell_usage[r, c]),
            ha="center",
            va="center",
            color="black",
            fontsize=11
        )

ax.set_xticks(range(7))
ax.set_yticks(range(7))

ax.set_xlabel("Column")
ax.set_ylabel("Row")
ax.set_title("Tower Placement Frequency Across Agents")

plt.colorbar(im, ax=ax, label="Number of agents using cell")

ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
ax.grid(which="minor", color="black", linestyle="-", linewidth=0.5)

plt.tight_layout()
plt.savefig("Heatmap Agent Placement.png", dpi=300, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(8, 7))
groups = [
    group["weakest"].values
    for _, group in merged.groupby("layout_label")
]
layout_names = [
    name
    for name, group in merged.groupby("layout_label")
]
bins = np.arange(0, 1.05, 0.05)

ax.hist(groups, bins=bins, edgecolor="black",stacked = True,label = layout_names)

ax.set_xlabel("Win rate against Weakest Intruder")
ax.set_ylabel("Number of agents")
ax.set_title("Distribution of Weakest Intruder Win Rates")
ax.legend()
plt.tight_layout()
plt.savefig("Distribution of Win Rate.png", dpi=300, bbox_inches="tight")
plt.show()