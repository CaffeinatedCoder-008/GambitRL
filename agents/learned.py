import pickle
 
from config import MODELS_DIR
from environment.state import Phase
from agents.shield import ShieldAgent, END_DEPLOYMENT, PLACE
 
MAX_ACTIONS_PER_TURN = 50     
 
 
def model_path(seed):
    return MODELS_DIR / f"shield_q_seed{seed}.pkl"
 
 
def list_model_seeds():
    seeds = []
    for path in MODELS_DIR.glob("shield_q_seed*.pkl"):
        seeds.append(int(path.stem.replace("shield_q_seed", "")))
    return sorted(seeds)
 
 
def load_q_table(seed):
    with open(model_path(seed), "rb") as f:
        return pickle.load(f)
 
 
def describe_action(action):
    if action[0] == PLACE:
        _, tower_type, (row, col) = action
        return f"{tower_type} at ({row},{col})"
    return "ends its turn"
 
 
def make_learned_shield(q_table):
    # States the agent saw during training, so we can tell "known" from "never seen".
    known_states = {state for state, _ in q_table}
 
    class LearnedShield:
        def __init__(self, game, seed):
            self.agent = ShieldAgent(game_state=game, seed=seed, epsilon=0)
            self.agent.q_table = q_table
 
        def act_once(self, game):
            if game.phase != Phase.SHIELD_DEPLOYMENT:
                return None
 
            state = self.agent.get_state(game)
            known = state in known_states
            valid_actions = self.agent.get_valid_actions(game)
            action = self.agent.choose_action(state, valid_actions)
 
            success, _ = self.agent.apply_action(game, action)
            if not success:                                  # should not happen; never get stuck
                action = (END_DEPLOYMENT,)
                self.agent.apply_action(game, action)
            return action, known
 
        def play_turn(self, game):
            for _ in range(MAX_ACTIONS_PER_TURN):
                if game.phase != Phase.SHIELD_DEPLOYMENT:
                    return
                self.act_once(game)
            raise RuntimeError("Shield turn did not finish")
 
    return LearnedShield
 
 
load_shield = make_learned_shield      # old name, kept so earlier notes still make sense
 
 
def load_learned_shield(seed, game):
    if not model_path(seed).exists():
        found = list_model_seeds()
        print(f"No trained agent for seed {seed} in {MODELS_DIR}.")
        print("Available seeds:", found if found else "none (train some with experiments.training)")
        return None
    return make_learned_shield(load_q_table(seed))(game, seed)