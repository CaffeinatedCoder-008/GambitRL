import json
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np

from environment.state import GameState, Phase
from environment.map_generator import generate_map
from environment.mechanics import resolve_wave, start_next_wave
from environment.rewards import shield_wave_reward, terminal_reward
from agents.shield import ShieldAgent
from agents.scripted import RandomIntruder, StackIntruder, SpreadIntruder

TRAIN_INTRUDERS = [RandomIntruder, StackIntruder, SpreadIntruder]
MAP_SEED = 44
routes, obstacles = generate_map(MAP_SEED)

EPISODES = 200_000
REPORT_EVERY = 1_000
SEEDS = [0, 1, 2, 3, 4]


BASELINES = {
    "Random Shield": (43.5 + 13.0 + 60.5) / 3 / 100,
    "Even Shield": (52.5 + 11.0 + 73.0) / 3 / 100,
    "Stack Shield": (32.5 + 15.0 + 50.0) / 3 / 100,
}

EVAL_SEED_START = 10_000_000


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
        game_seed = seed * 1_000_000 + episode
        intruder_class = chooser.choice(TRAIN_INTRUDERS)
        intruder = intruder_class(game_seed + 10_000)

        wins += play_training_episode(agent, intruder, game_seed)
        agent.decay_epsilon(decay)

        if (episode + 1) % report_every == 0:
            win_rates.append(wins / report_every)
            print(f"seed {seed}  episode {episode + 1:>6}  win rate {wins / report_every:.3f}  "
                  f"epsilon {agent.epsilon:.3f}  states {len(agent.q_table)}")
            wins = 0

    return agent, win_rates


def train_many(seeds, episodes, report_every):
    curves = []
    for seed in seeds:
        agent, win_rates = train(episodes, report_every, seed)
        curves.append(win_rates)

        with open(f"shield_q_seed{seed}.pkl", "wb") as f:     # keep every trained agent
            pickle.dump(agent.q_table, f)

        with open("training_curves.json", "w") as f:          # saved after each seed, so a
            json.dump({"report_every": report_every,          # crash never loses finished runs
                       "seeds": seeds[:len(curves)],
                       "curves": curves}, f)
    return curves


def moving_average(values, window):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_curves(curves, report_every, window=5, filename="training_curves.png"):
    curves = np.array(curves)                       # shape: (seeds, checkpoints)
    smooth = np.array([moving_average(c, window) for c in curves])
    x = (np.arange(smooth.shape[1]) + window) * report_every / 1000   # thousands of episodes

    mean = smooth.mean(axis=0)
    low, high = smooth.min(axis=0), smooth.max(axis=0)

    plt.figure(figsize=(8, 5))
    plt.fill_between(x, low, high, alpha=0.25, label="min-max over seeds")
    plt.plot(x, mean, linewidth=2, label=f"learned Shield (mean of {len(curves)} seeds)")

    for name, value in BASELINES.items():
        plt.axhline(value, linestyle="--", linewidth=1, color="gray")
        plt.text(x[-1], value, f" {name}", va="center", fontsize=8, color="gray")

    plt.xlabel("Training episodes (thousands)")
    plt.ylabel("Win rate vs training Intruders")
    plt.title(f"Learning curve ({window}-point moving average)")
    plt.ylim(0, 1)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)       # save BEFORE show, or the image is blank
    plt.show()


if __name__ == "__main__":
    curves = train_many(SEEDS, EPISODES, REPORT_EVERY)
    plot_curves(curves, REPORT_EVERY)