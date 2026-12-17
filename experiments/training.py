"""Train Shield agents with tabular Q-learning against the scripted training Intruders.

    python -m experiments.training --seeds 5-29 --episodes 200000

Each training seed gives one agent, saved to models/shield_q_seed<N>.pkl. Its learning
curve goes to results/curves/. Seeds are independent, so you can run several terminals
at once, each with a different --seeds range (for example 5-10, 11-16, ...).
"""

import argparse
import json
import pickle
import random

from config import (CURVES_DIR, EVAL_SEED_START, INTRUDER_SEED_OFFSET, MODELS_DIR,
                    TRAIN_SEED_STRIDE, load_map)
from environment.state import GameState, Phase
from environment.mechanics import resolve_wave, start_next_wave
from environment.rewards import shield_wave_reward, terminal_reward
from agents.shield import ShieldAgent
from agents.scripted import TRAINING_INTRUDERS

routes, obstacles = load_map()


def play_training_episode(agent, intruder, seed):
    game = GameState(routes, obstacles, seed)
    pending = None

    for _ in range(1000):
        if game.phase == Phase.SHIELD_DEPLOYMENT:
            state = agent.get_state(game)
            valid_actions = agent.get_valid_actions(game)
            action = agent.choose_action(state, valid_actions)

            if pending is not None:
                agent.update(*pending, state, valid_actions, done=False)
            agent.apply_action(game, action)
            pending = (state, action, 0.0)

        elif game.phase == Phase.INTRUDER_DEPLOYMENT:
            intruder.act(game)

        elif game.phase == Phase.WAVE_RESOLUTION:
            health = game.base_health
            shield_spending = game.shield_wave_spending
            intruder_spending = game.wave_spending

            resolve_wave(game, game.rng)
            intruder.damage_by_route = list(game.base_damage_by_route)

            damage = health - max(0, game.base_health)
            reward = shield_wave_reward(damage, shield_spending, intruder_spending, game)

            state, action, _ = pending
            pending = (state, action, reward)

        elif game.phase == Phase.EPISODE_STATUS:
            success, message = start_next_wave(game)
            if not success:
                state, action, reward = pending
                reward += terminal_reward(message)[0]
                agent.update(state, action, reward, None, [], done=True)
                return message == "Shield wins"

    raise RuntimeError("Episode did not finish")


def train(episodes=20000, report_every=1000, seed=0):
    agent = ShieldAgent(GameState(routes, obstacles), seed=seed)
    chooser = random.Random(seed)
    decay = 0.05 ** (1 / (0.8 * episodes))          # reach epsilon 0.05 at 80% of training

    win_rates = []
    wins = 0
    for episode in range(episodes):
        # Every training seed gets its own range of game seeds, so runs differ.
        game_seed = seed * TRAIN_SEED_STRIDE + episode
        intruder_class = chooser.choice(TRAINING_INTRUDERS)
        intruder = intruder_class(game_seed + INTRUDER_SEED_OFFSET)

        wins += play_training_episode(agent, intruder, game_seed)
        agent.decay_epsilon(decay)

        if (episode + 1) % report_every == 0:
            win_rates.append(wins / report_every)
            print(f"seed {seed}  episode {episode + 1:>6}  win rate {wins / report_every:.3f}  "
                  f"epsilon {agent.epsilon:.3f}  states {len(agent.q_table)}", flush=True)
            wins = 0

    return agent, win_rates


def train_many(seeds, episodes, report_every):
    """Train one agent per seed. Everything is saved as each seed finishes, so a crash
    never loses the runs that already completed."""
    if episodes > TRAIN_SEED_STRIDE:
        raise ValueError("Too many episodes: one seed's games would overlap the next seed's")
    if max(seeds) * TRAIN_SEED_STRIDE + episodes >= EVAL_SEED_START:
        raise ValueError("Training games would overlap the evaluation seeds; "
                         "raise EVAL_SEED_START in config.py")

    MODELS_DIR.mkdir(exist_ok=True)
    CURVES_DIR.mkdir(parents=True, exist_ok=True)
    curves_file = CURVES_DIR / f"curves_seeds_{min(seeds)}-{max(seeds)}.json"

    curves = []
    for seed in seeds:
        agent, win_rates = train(episodes, report_every, seed)
        curves.append(win_rates)

        with open(MODELS_DIR / f"shield_q_seed{seed}.pkl", "wb") as f:
            pickle.dump(agent.q_table, f)

        with open(curves_file, "w") as f:
            json.dump({"report_every": report_every,
                       "episodes": episodes,
                       "seeds": list(seeds[:len(curves)]),
                       "curves": curves}, f)
    return curves


def parse_seeds(text):
    """'5-29' -> [5, ..., 29];  '0,1,4' -> [0, 1, 4]"""
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(part) for part in text.split(",")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0", help="e.g. 5-29 or 0,1,4")
    parser.add_argument("--episodes", type=int, default=200_000)
    parser.add_argument("--report-every", type=int, default=1_000)
    args = parser.parse_args()

    train_many(parse_seeds(args.seeds), args.episodes, args.report_every)
