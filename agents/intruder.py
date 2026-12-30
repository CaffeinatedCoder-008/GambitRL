import random
from config import MAP_SEED,load_map
from environment.mechanics import deploy_intruder
from environment.state import GameState,Phase

class IntruderAgent:
    def __init__(self, game_state, alpha=0.1, gamma=0.95, epsilon=1.0, seed=None):
            self.q_table = {}
            self.alpha = alpha
            self.gamma = gamma
            self.epsilon = epsilon
            self.rng = random.Random(seed)
            
            self.game = game_state
            self.last_wave_spending = [0] * len(game_state.routes)
            self.last_wave_damage = [0] * len(game_state.routes)
    
    def _can_spend(self):
        return min(
            self.game.intruder_budget,
            self.game.wave_spending_cap - self.game.wave_spending
        )

    def _route_defence(self):
        defence = [0.0]* len(self.game.routes)

        for tower in self.game.towers:
            if not tower.is_alive:
                   continue
            for route_id, route in enumerate(self.game.routes):
                in_range = any(((tower.position[0] - r) ** 2 + (tower.position[1] - c) ** 2) ** 0.5<= tower.attack_range for (r, c) in route)
                if in_range:
                    defence[route_id] += tower.damage / tower.attack_interval
        return defence

    def _update_wave_history(self,spending_route,damage_route):
        self.last_wave_spending = spending_route.copy()
        self.last_wave_damage = damage_route.copy()

    def _history_buckets(self):
        spending = tuple(x // 25 for x in self.last_wave_spending)
        damage = tuple(x // 10 for x in self.last_wave_damage)

        return *spending, *damage
    
    def get_state(self):
        return (
            self.game.intruder_budget // 25,
            self._can_spend() // 30,
            *(tuple(min(int(value//10),5) for value in self._route_defence())),
            self.game.base_health // 25,
            min(self.game.wave_number, 5),
            *self._history_buckets()
        )
    
    def get_valid_actions(self):
        if self._can_spend() >=25:
            return [("DEPLOY",route_id) for route_id in range(len(self.game.routes))]
        return []
    
    def apply_action(self, action):
            _, route_id = action
            return deploy_intruder(self.game, "Melee", route_id)

    def get_q(self, state, action):
                return self.q_table.get((state, action), 0.0)
       
    def choose_action(self, state, valid_actions):
   
           if self.rng.random() < self.epsilon:
               return self.rng.choice(valid_actions)
   
           best_value = max(self.get_q(state, a) for a in valid_actions)
           best_actions = [a for a in valid_actions if self.get_q(state, a) == best_value]
           return self.rng.choice(best_actions)

    def update(self, state, action, reward, next_state, next_valid_actions, done):
            old_value = self.get_q(state, action)
    
            if done:
                target = reward
            else:
                best_next = max(self.get_q(next_state, a) for a in next_valid_actions)
                target = reward + self.gamma * best_next
    
            self.q_table[(state, action)] = old_value + self.alpha * (target - old_value)

    def decay_epsilon(self,decay=0.995,minimum=0.05):
         self.epsilon = max(minimum,(self.epsilon*decay))

if __name__ == "__main__":
    from config import MAP_SEED, load_map
    from environment.state import GameState

    routes, obstacles = load_map()
    game = GameState(routes, obstacles, MAP_SEED)
    agent = IntruderAgent(game, seed=0)

    print(agent.get_state())

    print(len(agent.get_valid_actions()))
    # print(agent.get_valid_actions())
    game.phase = Phase.INTRUDER_DEPLOYMENT
    x = agent.apply_action(("DEPLOY",1))[0]
    print((x))
    print(agent.get_state())

    