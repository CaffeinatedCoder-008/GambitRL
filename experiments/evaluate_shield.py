import pickle
import pandas as pd
from environment.map_generator import generate_map
from environment.state import GameState,Phase
from agents.shield import ShieldAgent
from agents.scripted import ALL_INTRUDERS
from experiments.evaluation import evaluate

seeds = [0,1,2,3,4]
MAP_SEED = 44
EVAL_SEED_START = 10_000_000

def load_shield(q_table):
    class ShieldWrapper:
        def __init__(self,game,seed):
            self.agent = ShieldAgent(game_state=game,seed=seed,epsilon=0)
            self.agent.q_table = q_table

        def play_turn(self,game_state):
            while game_state.phase == Phase.SHIELD_DEPLOYMENT:
                state = self.agent.get_state(game_state)
                valid_actions = self.agent.get_valid_actions(game_state=game_state)
                action  = self.agent.choose_action(state,valid_actions=valid_actions)

                success,_ = self.agent.apply_action(game_state,action)
                if not success:
                    self.agent.apply_action(game_state, ("END_DEPLOYMENT",))
                    break
    return ShieldWrapper

if __name__=='__main__':
    q_tables = {}
    df = pd.DataFrame()
    for seed in seeds:
        with open(f'shield_q_seed{seed}.pkl','rb') as f:
            q_tables[seed] = pickle.load(f)

        shield = load_shield(q_table=q_tables[seed])
        win_rates = []
        for intruder_name,intruder_class in ALL_INTRUDERS.items():
            
            result= evaluate(shield,intruder_class,EVAL_SEED_START,episodes=300)
            win_rates.append(result["win_rate"])
        
        col = pd.Series(win_rates,index=['Random Intruder','Stack Intruder', 'Spread Intruder', 'Weakest Intruder', 'Adaptive Intruder'])
        df[f'Agent {seed+1}'] = col
    print(df)
    print(df.mean(axis=1))
    print(df.std(axis = 1))