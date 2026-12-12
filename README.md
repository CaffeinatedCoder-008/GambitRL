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

## Agents and strategies

The repository currently contains:

- **Q-learning Shield agent** (`agents/shield.py`): uses a tabular Q-table, epsilon-greedy action selection, and the standard learning-rate/discount update.
- **Scripted Intruders** (`agents/scripted.py`): random, stack, spread, weakest-route, and adaptive route-selection strategies.
- **Baseline Shields** (`agents/baseline.py`): random, even-coverage, and stack placement strategies.

The scripted and baseline agents provide opponents and reference strategies for evaluation. The learning implementation and training workflow are still under development.

## Evaluation

`experiments/evaluation.py` runs episodes between baseline Shield strategies and scripted Intruder strategies and reports a matchup win-rate matrix. It also calculates average remaining base health and other summary statistics.

## Visualisation

The project includes:

- `visualization/boards.py` for a Matplotlib board view.
- `visualization/pygame_renderer.py` for an interactive Pygame representation with deployment controls, wave progression, health bars, and a status panel.

## Repository layout

```text
GambitRL/
├── agents/
│   ├── baseline.py
│   ├── intruder.py
│   ├── scripted.py
│   └── shield.py
├── environment/
│   ├── entities.py
│   ├── game.py
│   ├── map_generator.py
│   ├── mechanics.py
│   ├── rewards.py
│   └── state.py
├── experiments/
│   ├── evaluation.py
│   └── training.py
├── visualization/
│   ├── boards.py
│   └── pygame_renderer.py
├── main.py
└── baselines.txt
```

## Running the project

Run commands from the directory containing the `GambitRL` folder so that package imports such as `environment` and `agents` resolve correctly.

For the initial board view:

```bash
python -m GambitRL.main
```

For baseline matchup evaluation, run from inside the `GambitRL` directory:

```bash
python -m experiments.evaluation
```

The visual game can be launched with:

```bash
python -m visualization.pygame_renderer
```

Install the required third-party packages if they are not already available:

```bash
pip install pygame matplotlib numpy
```

## Current development status

The repository contains the core grid environment, entity definitions, game mechanics, reward functions, baseline strategies, a tabular Q-learning Shield agent, evaluation code, and visualisation code. The training workflow is not yet implemented in the supplied project files. Further work includes completing and validating training, evaluating learned behaviour against the scripted baselines, and refining the multi-agent learning setup.
