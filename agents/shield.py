import random

from environment.state import Phase
from environment.mechanics import is_valid_placement, deploy_tower
from environment.entities import Tower

PLACE = "PLACE"
END_DEPLOYMENT = "END_DEPLOYMENT"

TOWER_CODES = {name: index + 1 for index, name in enumerate(Tower.TOWER_CONFIGS)}

class ShieldAgent:

    def __init__(self, game_state, alpha=0.1, gamma=0.95, epsilon=1.0, seed=None):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)

        self.slot_routes = self.build_slot_routes(game_state)
        self.slots = sorted(self.slot_routes)

    def build_slot_routes(self, game_state):
        slot_routes = {}
        rows, cols = game_state.dimensions
        tower_range = Tower.TOWER_CONFIGS["Flash"]["range"]

        for r in range(rows):
            for c in range(cols):
                if not is_valid_placement(game_state, (r, c)):
                    continue

                covered = set()
                for route_id, route in enumerate(game_state.routes):
                    for (route_r, route_c) in route:
                        distance = ((r - route_r) ** 2 + (c - route_c) ** 2) ** 0.5
                        if distance <= tower_range:
                            covered.add(route_id)
                            break

                slot_routes[(r, c)] = covered

        return slot_routes

    def can_spend(self, game_state):
        return min(
            game_state.shield_budget,
            game_state.shield_wave_spending_cap - game_state.shield_wave_spending
        )

    def get_state(self, game_state):

        occupied = {
            tower.position: TOWER_CODES[tower.name]
            for tower in game_state.towers
            if tower.is_alive
        }
        layout = tuple(occupied.get(slot, 0) for slot in self.slots)

        return (
            game_state.shield_budget // 30,
            self.can_spend(game_state) // 30,
            *layout,
            game_state.base_health // 25,
            min(game_state.wave_number, 5),
        )

    def get_valid_actions(self, game_state):
        can_spend = self.can_spend(game_state)
        actions = []

        for cell in self.slots:
            if not is_valid_placement(game_state, cell):
                continue
            for tower_type, config in Tower.TOWER_CONFIGS.items():
                if config["cost"] <= can_spend:
                    actions.append((PLACE, tower_type, cell))

        actions.append((END_DEPLOYMENT,))
        return actions

    def apply_action(self, game_state, action):
        if action[0] == END_DEPLOYMENT:
            game_state.phase = Phase.INTRUDER_DEPLOYMENT
            return True, "Deployment ended"

        if action[0] == PLACE:
            _, tower_type, cell = action
            return deploy_tower(game_state, tower_type, cell)

        return False, "Unknown action"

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

    def decay_epsilon(self, decay=0.995, minimum=0.05):
        self.epsilon = max(minimum, self.epsilon * decay)

if __name__ == "__main__":
    from config import MAP_SEED, load_map
    from environment.state import GameState

    routes, obstacles = load_map()
    game = GameState(routes, obstacles, MAP_SEED)
    agent = ShieldAgent(game, seed=0)

    print(agent.get_state(game))
    print(len(agent.get_valid_actions(game)))
    print(agent.apply_action(game, (PLACE, "Tank", (1, 2)))[0])
    print(agent.get_state(game))
