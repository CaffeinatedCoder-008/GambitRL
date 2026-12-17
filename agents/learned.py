"""A trained Shield, wrapped so the evaluation code can play it like a baseline."""

import pickle

from config import MODELS_DIR
from environment.state import Phase
from agents.shield import ShieldAgent, END_DEPLOYMENT


def model_path(seed):
    return MODELS_DIR / f"shield_q_seed{seed}.pkl"


def list_model_seeds():
    """Training seeds of every saved agent in models/, sorted."""
    seeds = []
    for path in MODELS_DIR.glob("shield_q_seed*.pkl"):
        seeds.append(int(path.stem.replace("shield_q_seed", "")))
    return sorted(seeds)


def load_q_table(seed):
    with open(model_path(seed), "rb") as f:
        return pickle.load(f)


def make_learned_shield(q_table):
    """Return a Shield class that plays greedily from q_table and never learns.

    evaluation.run_episode creates the Shield with (game, seed), so the table is
    baked into the class here instead of being passed in.
    """

    class LearnedShield:
        def __init__(self, game, seed):
            self.agent = ShieldAgent(game_state=game, seed=seed, epsilon=0)
            self.agent.q_table = q_table

        def play_turn(self, game):
            # Unlike the baselines, the learned Shield may choose END_DEPLOYMENT itself.
            while game.phase == Phase.SHIELD_DEPLOYMENT:
                state = self.agent.get_state(game)
                valid_actions = self.agent.get_valid_actions(game)
                action = self.agent.choose_action(state, valid_actions)

                success, _ = self.agent.apply_action(game, action)
                if not success:
                    self.agent.apply_action(game, (END_DEPLOYMENT,))
                    break

    return LearnedShield


load_shield = make_learned_shield      # old name, kept so earlier notes still make sense
