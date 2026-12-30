import argparse
import pickle

import numpy as np
import matplotlib.pyplot as plt

from config import (
    TRAIN_SEED_STRIDE,
    EVAL_SEED_START,
    MODELS_DIR,
    load_map
)
from environment.state import GameState, Phase
from agents.learned import load_q_table, make_learned_shield
from agents.intruder import IntruderAgent
from environment.mechanics import resolve_wave, start_next_wave
from environment.rewards import intruder_wave_reward, terminal_reward


SHIELD_SEEDS = [0, 23, 1,33, 17, 34, 13]
ROUTES, OBSTACLES = load_map()


def attach_game(intruder_agent, game):
    intruder_agent.game = game
    intruder_agent.last_wave_spending = [0] * len(game.routes)
    intruder_agent.last_wave_damage = [0] * len(game.routes)


def play_training_episode(intruder_agent, shield, game):
    pending = None
    spending_route = [0] * len(game.routes)

    attach_game(intruder_agent, game)

    for _ in range(1000):

        if game.phase == Phase.SHIELD_DEPLOYMENT:
            shield.play_turn(game)

        elif game.phase == Phase.INTRUDER_DEPLOYMENT:
            state = intruder_agent.get_state()
            valid_actions = intruder_agent.get_valid_actions()

            if not valid_actions:
                game.phase = Phase.WAVE_RESOLUTION
                continue

            action = intruder_agent.choose_action(state, valid_actions)

            if pending is not None:
                intruder_agent.update(
                    *pending,
                    state,
                    valid_actions,
                    done=False
                )

            intruder_agent.apply_action(action)

            _, route_id = action
            spending_route[route_id] += 25

            pending = (state, action, 0.0)

        elif game.phase == Phase.WAVE_RESOLUTION:
            health_before = game.base_health
            shield_spend = game.shield_wave_spending
            intruder_spend = game.wave_spending

            resolve_wave(game, game.rng)

            damage = health_before - max(0, game.base_health)
            reward = intruder_wave_reward(
                damage,
                shield_spend,
                intruder_spend,
                game
            )

            damage_route = list(game.base_damage_by_route)

            intruder_agent._update_wave_history(
                spending_route,
                damage_route
            )

            spending_route = [0] * len(game.routes)

            if pending is not None:
                state, action, _ = pending
                pending = (state, action, reward)

        elif game.phase == Phase.EPISODE_STATUS:
            success, message = start_next_wave(game)

            if not success:
                if pending is not None:
                    state, action, reward = pending
                    reward += terminal_reward(message)[1]

                    intruder_agent.update(
                        state,
                        action,
                        reward,
                        None,
                        [],
                        done=True
                    )

                return message == "Intruder wins"

    raise RuntimeError(
        f"Episode did not finish: phase={game.phase}, "
        f"wave={game.wave_number}, "
        f"intruder_budget={game.intruder_budget}, "
        f"shield_towers={len(game.towers)}"
    )


def play_eval_episode(intruder_agent, game, shield):
    spending_route = [0] * len(game.routes)

    attach_game(intruder_agent, game)

    for _ in range(1000):

        if game.phase == Phase.SHIELD_DEPLOYMENT:
            shield.play_turn(game)

        elif game.phase == Phase.INTRUDER_DEPLOYMENT:
            state = intruder_agent.get_state()
            valid_actions = intruder_agent.get_valid_actions()

            if not valid_actions:
                game.phase = Phase.WAVE_RESOLUTION
                continue

            action = intruder_agent.choose_action(state, valid_actions)

            intruder_agent.apply_action(action)

            _, route_id = action
            spending_route[route_id] += 25

        elif game.phase == Phase.WAVE_RESOLUTION:
            resolve_wave(game, game.rng)

            damage_route = list(game.base_damage_by_route)

            intruder_agent._update_wave_history(
                spending_route,
                damage_route
            )

            spending_route = [0] * len(game.routes)

        elif game.phase == Phase.EPISODE_STATUS:
            success, message = start_next_wave(game)

            if not success:
                return message == "Intruder wins"

    raise RuntimeError(
        f"Evaluation episode did not finish: "
        f"phase={game.phase}, wave={game.wave_number}"
    )


def evaluate_intruder(
    intruder_agent,
    shield_seed,
    episodes=300,
    start_seed=EVAL_SEED_START
):
    saved_epsilon = intruder_agent.epsilon
    intruder_agent.epsilon = 0

    wins = 0

    try:
        for i in range(episodes):
            game_seed = start_seed + i
            game = GameState(ROUTES, OBSTACLES, game_seed)

            shield = make_learned_shield(
                load_q_table(shield_seed)
            )(game, shield_seed)

            wins += play_eval_episode(
                intruder_agent,
                game,
                shield
            )

    finally:
        intruder_agent.epsilon = saved_epsilon

    return wins / episodes


def train_curriculum(
    shield_seeds,
    episodes_per_stage=20000,
    report_every=1000,
    seed=0,
    eval_episodes=300
):
    intruder_agent = IntruderAgent(
        GameState(ROUTES, OBSTACLES),
        seed=seed
    )

    stage_curves = {}
    retention_table = {}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for stage_index, shield_seed in enumerate(shield_seeds):

        print(f"\n{'=' * 55}")
        print(f"STAGE {stage_index + 1}/{len(shield_seeds)}")
        print(f"Training against Shield {shield_seed}")
        print(f"{'=' * 55}")

        q_table = load_q_table(shield_seed)

        intruder_agent.epsilon = min(
            intruder_agent.epsilon + 0.4,
            1.0
        )

        decay = 0.05 ** (1 / (0.8 * episodes_per_stage))

        wins = 0
        curve = []

        for episode in range(episodes_per_stage):

            game_seed = (
                seed * TRAIN_SEED_STRIDE
                + stage_index * episodes_per_stage
                + episode
            )

            game = GameState(
                ROUTES,
                OBSTACLES,
                game_seed
            )

            shield_agent = make_learned_shield(q_table)(
                game,
                shield_seed
            )

            wins += play_training_episode(
                intruder_agent,
                shield_agent,
                game
            )

            intruder_agent.decay_epsilon(decay)

            if (episode + 1) % report_every == 0:

                win_rate = wins / report_every
                curve.append(win_rate)

                print(
                    f"Shield {shield_seed} | "
                    f"Episode {episode + 1:>6} | "
                    f"Win rate {win_rate:.3f} | "
                    f"Epsilon {intruder_agent.epsilon:.4f} | "
                    f"Q-states {len(intruder_agent.q_table)}",
                    flush=True
                )

                wins = 0

        stage_curves[shield_seed] = curve

        checkpoint_path = (
            MODELS_DIR
            / f"intruder_curriculum_stage_{stage_index + 1}_shield_{shield_seed}.pkl"
        )

        with open(checkpoint_path, "wb") as f:
            pickle.dump(intruder_agent.q_table, f)

        print(f"\nEvaluating retention after Shield {shield_seed}...")

        for earlier_seed in shield_seeds[:stage_index + 1]:

            win_rate = evaluate_intruder(
                intruder_agent,
                earlier_seed,
                episodes=eval_episodes
            )

            retention_table[
                (stage_index, earlier_seed)
            ] = win_rate

            print(
                f"Shield {earlier_seed}: "
                f"{win_rate:.3f} "
                f"({win_rate * 100:.1f}%)"
            )

        with open(MODELS_DIR / "curriculum_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "shield_seeds": shield_seeds,
                    "stage_curves": stage_curves,
                    "retention_table": retention_table
                },
                f
            )

    final_path = MODELS_DIR / "intruder_curriculum_final.pkl"

    with open(final_path, "wb") as f:
        pickle.dump(intruder_agent.q_table, f)

    return intruder_agent, stage_curves, retention_table


def plot_training_curves(stage_curves, shield_seeds, report_every):

    plt.figure(figsize=(12, 6))

    for shield_seed in shield_seeds:

        if shield_seed not in stage_curves:
            continue

        curve = stage_curves[shield_seed]

        episodes = np.arange(1, len(curve) + 1) * report_every

        plt.plot(
            episodes,
            curve,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=f"Shield {shield_seed}"
        )

    plt.xlabel("Training Episodes")
    plt.ylabel("Intruder Win Rate")
    plt.title("Intruder Curriculum Training Progress")
    plt.ylim(0, 1)
    plt.xlim(left=0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = MODELS_DIR / "curriculum_training_curves.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()

    print(f"Saved: {path}")


def plot_retention_heatmap(
    retention_table,
    shield_seeds
):

    num_stages = len(shield_seeds)

    matrix = np.full(
        (num_stages, num_stages),
        np.nan
    )

    for stage_index in range(num_stages):

        for column_index, shield_seed in enumerate(shield_seeds):

            key = (stage_index, shield_seed)

            if key in retention_table:
                matrix[stage_index, column_index] = (
                    retention_table[key]
                )

    fig, ax = plt.subplots(figsize=(11, 7))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#dddddd")

    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(num_stages))
    ax.set_xticklabels(
        [f"Shield {seed}" for seed in shield_seeds]
    )

    ax.set_yticks(range(num_stages))
    ax.set_yticklabels(
        [f"After Stage {i + 1}" for i in range(num_stages)]
    )

    ax.set_xlabel("Evaluation Against Shield")
    ax.set_ylabel("Curriculum Stage Completed")
    ax.set_title("Intruder Retention Across Curriculum Stages")

    for i in range(num_stages):
        for j in range(num_stages):

            value = matrix[i, j]

            if np.isnan(value):
                label = "—"
                color = "black"
            else:
                label = f"{value * 100:.1f}%"
                color = "white" if value < 0.5 else "black"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=10
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Intruder Evaluation Win Rate"
    )

    plt.tight_layout()

    path = MODELS_DIR / "curriculum_retention_heatmap.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()

    print(f"Saved: {path}")


def plot_all_results(
    stage_curves,
    retention_table,
    shield_seeds,
    report_every
):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    plot_training_curves(
        stage_curves,
        shield_seeds,
        report_every
    )

    plot_retention_heatmap(
        retention_table,
        shield_seeds
    )


def main():

    parser = argparse.ArgumentParser(
        description="Curriculum Training for GambitRL Intruder"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--report-every",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=300
    )

    parser.add_argument(
        "--shields",
        type=int,
        nargs="+",
        default=SHIELD_SEEDS
    )

    args = parser.parse_args()

    agent, curves, retention = train_curriculum(
        shield_seeds=args.shields,
        episodes_per_stage=args.episodes,
        report_every=args.report_every,
        seed=args.seed,
        eval_episodes=args.eval_episodes
    )

    plot_all_results(
        curves,
        retention,
        args.shields,
        args.report_every
    )

    print("\nFinal evaluation results:")

    for shield_seed in args.shields:
        key = (len(args.shields) - 1, shield_seed)

        if key in retention:
            print(
                f"Shield {shield_seed}: "
                f"{retention[key] * 100:.2f}%"
            )

    print(f"\nFinal Q-table states: {len(agent.q_table)}")


if __name__ == "__main__":
    main()