# GambitRL

GambitRL is a toy model, grid tower-defense simulation designed as a testbed for studying budget-constrained strategic decision-making and multi-agent reinforcement learning.

## Core idea

Two opposing agents compete over a sequence of waves:

- **Shield (defender):** spends a limited budget deploying defensive towers to protect the base.
- **Intruder (attacker):** spends a limited budget deploying units and selecting routes to reach the base.

The environment is designed to support both hand-crafted strategies and learning-based agents.

## Environment

- **Board:** 7 × 7 grid.
- **Routes:** three predefined paths from the spawn at `(0, 0)` to the base at `(6, 6)`.
- **Obstacles:** six cells are randomly selected from cells not occupied by the routes; map generation accepts a seed for reproducibility.
- **Episode:** up to ten waves, subject to the terminal conditions implemented by the environment.
- **Phases:** Shield deployment, Intruder deployment, wave resolution, and episode status/terminal handling.

## Game entities

### Towers

The current tower configurations are defined in `environment/entities.py`:

| Tower | Cost | Health | Damage | Attack interval |
|---|---:|---:|---:|---:|
| Flash | 30 | 45 | 15 | 1 |
| Tank | 50 | 90 | 30 | 2 |

Both tower configurations currently use an attack range of 1.

### Intruders

The current unit configuration is **Melee**:

| Unit | Cost | Health | Damage | Steps per turn | Base damage |
|---|---:|---:|---:|---:|---:|
| Melee | 25 | 30 | 10 | 1 | 25 |

## Budgets and rewards

The current values are configured in `environment/state.py`:

- Shield starting budget: **180 coins**.
- Intruder starting budget: **125 coins**.
- Intruder per-wave spending cap: derived from the configured `epsilon` value and initial Intruder budget.
- Shield per-wave spending cap: derived from the configured `shield_kappa` value and initial Shield budget.

Reward functions are defined in `environment/rewards.py`. The Intruder reward considers base damage and relative spending; the Shield reward is its negative. Terminal rewards provide an additional win/loss signal.

Combat has an 80% hit chance (`hit_chance` in `state.py`), and towers target the intruder furthest along its route.

## Agents

- **Shield, learned** (`agents/shield.py`): tabular Q-learning. Actions are "place Flash/Tank on slot X" or
  "end deployment". The state is a tuple of budget buckets, what stands on each of the 10 slots, base-health
  bucket and wave number. `agents/learned.py` wraps a trained Q-table so it can be evaluated like any other Shield.
- **Shield, baselines** (`agents/baselines.py`): random, even-spread and single-route-stack placement.
- **Intruders, scripted** (`agents/scripted.py`): random, stack, spread (used for training), and
  weakest-route and adaptive (held out: never trained against, only used for testing).
- **Intruder, learned** (`agents/intruder.py`): not written yet (Week 3).

The Shield is trained against scripted Intruders first so that the environment stays stationary while one agent
learns. Alternating and simultaneous two-agent training come after that.

## Results so far

Win rate of the Shield (%), 300 games per cell, on games never used in training
(`results/baselines.csv`, `results/agents.csv`):

| Shield | random | stack | spread | weakest (held out) | adaptive (held out) |
|---|---|---|---|---|---|
| Random placement | 57.0 | 27.7 | 73.7 | 3.3 | 30.0 |
| Even spread | 68.0 | 33.3 | 79.0 | 10.0 | 31.7 |
| Stack one route | 47.0 | 31.3 | 62.7 | 0.3 | 42.0 |
| **Learned Shield** (mean ± sd of 5 agents) | **90.7 ± 3.7** | **63.3 ± 13.4** | **98.1 ± 1.8** | **40.7 ± 30.2** | **52.1 ± 22.8** |

The standard error of each cell is about 2.5 points. Training curves for the learned Shield are in
`results/figures/learning_curve.png`. The learned agents differ a lot against the held-out Intruders;
`python -m experiments.layouts` shows why (the agents with the same balanced two-Tank opening do best).
Running notes are in `docs/notes.md`.

## Repository layout

```text
GambitRL/
├── config.py            map seed, evaluation seeds, folders (the one place to change them)
├── agents/              shield.py, baselines.py, scripted.py, learned.py, intruder.py
├── environment/         entities.py, map_generator.py, mechanics.py, rewards.py, state.py
├── experiments/         training.py, evaluation.py, evaluate_agents.py, layouts.py, plots.py
├── visualization/       boards.py (Matplotlib), pygame_renderer.py (playable game)
├── tests/               pytest tests
├── models/              trained Q-tables (*.pkl, not tracked by git)
├── results/             CSV tables, learning curves, figures
├── docs/notes.md        running notes
└── main.py              prints the setup and draws the board
```

## Running the project

Install the packages once:

```bash
pip install -r requirements.txt
```

Run everything from the repository root (the folder that contains `config.py`):

| What | Command |
|---|---|
| Train agents (one per seed) | `python -m experiments.training --seeds 0-4 --episodes 200000` |
| Baselines vs every scripted Intruder | `python -m experiments.evaluation` |
| Test every trained agent | `python -m experiments.evaluate_agents` |
| See what each agent builds in wave 1 | `python -m experiments.layouts` |
| Draw the learning curve | `python -m experiments.plots` |
| Play the game | `python -m visualization.pygame_renderer` |
| Run the tests | `python -m pytest` |

Training seeds are independent, so several terminals can each train a different range
(for example `--seeds 5-10` in one and `--seeds 11-16` in another).

## Seeds and the map

Every script gets the map and the evaluation seeds from `config.py`. A Q-table is only valid on the map it
was trained on, so the playable game, training and evaluation must all use the same one. A test checks that
no other file chooses its own map. Evaluation games start at `EVAL_SEED_START`, above every training seed,
so no agent is tested on a game it trained on.

## Status

Done: environment, baselines, scripted Intruders, tabular Q-learning Shield, multi-seed training and
evaluation, playable game. Next: train many more agents to test why some generalise (see `docs/notes.md`),
a Gymnasium wrapper, the learning Intruder, and alternating / simultaneous training.
