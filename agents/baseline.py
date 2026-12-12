import random

from agents.shield import ShieldAgent

class BaselineShield:
    def __init__(self, game_state, seed=None):
        self.agent = ShieldAgent(game_state)
        self.rng = random.Random(seed)

    def pick(self, game_state, place_actions):
        raise NotImplementedError

    def play_turn(self, game_state):
        while True:
            actions = self.agent.get_valid_actions(game_state)
            place_actions = [a for a in actions if a[0] == "PLACE"]
            if not place_actions:
                self.agent.apply_action(game_state, ("END_DEPLOYMENT",))
                return
            action = self.pick(game_state, place_actions)
            if action is None:
                self.agent.apply_action(game_state, ("END_DEPLOYMENT",))
                return
            self.agent.apply_action(game_state, action)

class RandomShield(BaselineShield):
    def pick(self, game_state, place_actions):
        return self.rng.choice(place_actions)

class EvenShield(BaselineShield):
    """Builds on whichever route currently has the fewest alive towers covering it."""

    def route_coverage(self, game_state):
        coverage = [0] * len(game_state.routes)
        for tower in game_state.towers:
            if tower.is_alive:
                for route_id in self.agent.slot_routes[tower.position]:
                    coverage[route_id] += 1
        return coverage

    def pick(self, game_state, place_actions):
        coverage = self.route_coverage(game_state)

        reachable = {route_id
                     for action in place_actions
                     for route_id in self.agent.slot_routes[action[2]]}
        lowest = min(coverage[route_id] for route_id in reachable)
        target = self.rng.choice([r for r in reachable if coverage[r] == lowest])

        candidates = [action for action in place_actions
                      if target in self.agent.slot_routes[action[2]]]
        return self.rng.choice(candidates)

class StackShield(BaselineShield):
    """Picks one route at the start of the episode and only ever builds there."""

    def __init__(self, game_state, seed=None):
        super().__init__(game_state, seed)
        self.route = self.rng.randrange(len(game_state.routes))

    def pick(self, game_state, place_actions):
        candidates = [action for action in place_actions
                      if self.route in self.agent.slot_routes[action[2]]]
        if not candidates:
            return None
        return self.rng.choice(candidates)

ALL_BASELINES = {
    "random": RandomShield,
    "even": EvenShield,
    "stack": StackShield,
}

if __name__ == "__main__":
    from environment.map_generator import generate_map
    from environment.state import GameState

    routes, obstacles = generate_map(44)

    for name, cls in ALL_BASELINES.items():
        game = GameState(routes, obstacles, 44)
        shield = cls(game, seed=1)
        shield.play_turn(game)
        print(name.ljust(7), [(t.name, t.position) for t in game.towers],
              "phase", game.phase.name)
