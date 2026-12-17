import random
from environment.mechanics import deploy_intruder
from environment.state import Phase

class ScriptedIntruder:
    name = "base"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def plan_wave(self, state):
        pass

    def choose_route(self, state, unit_index):
        raise NotImplementedError

    def act(self, state):
        self.plan_wave(state)

        deployed = []
        while True:
            route_id = self.choose_route(state, len(deployed))
            success, _ = deploy_intruder(state, "Melee", route_id)
            if not success:
                break
            deployed.append(route_id)

        state.phase = Phase.WAVE_RESOLUTION
        return deployed

    def route_defence(self, state):
        """Damage per turn that the alive towers can aim at each route."""
        defence = [0.0] * len(state.routes)
        for tower in state.towers:
            if not tower.is_alive:
                continue
            for route_id, route in enumerate(state.routes):
                in_range = any(
                    ((tower.position[0] - r) ** 2 + (tower.position[1] - c) ** 2) ** 0.5
                    <= tower.attack_range
                    for (r, c) in route
                )
                if in_range:
                    defence[route_id] += tower.damage / tower.attack_interval
        return defence

class RandomIntruder(ScriptedIntruder):
    name = "random"

    def choose_route(self, state, unit_index):
        return self.rng.randrange(len(state.routes))

class StackIntruder(ScriptedIntruder):
    """All units of a wave go down ONE route, chosen at random each wave."""
    name = "stack"

    def plan_wave(self, state):
        self.route = self.rng.randrange(len(state.routes))

    def choose_route(self, state, unit_index):
        return self.route

class SpreadIntruder(ScriptedIntruder):
    """Units are split evenly: route 0, 1, 2, 0, 1, 2, ... from a random start."""
    name = "spread"

    def plan_wave(self, state):
        self.start = self.rng.randrange(len(state.routes))

    def choose_route(self, state, unit_index):
        return (self.start + unit_index) % len(state.routes)

class WeakestRouteIntruder(ScriptedIntruder):
    name = "weakest"

    def plan_wave(self, state):
        defence = self.route_defence(state)
        minimum_defence = min(defence)
        weakest = [route_id for route_id, value in enumerate(defence)
                   if value == minimum_defence]
        self.route = self.rng.choice(weakest)

    def choose_route(self, state, unit_index):
        return self.route

class AdaptiveIntruder(ScriptedIntruder):
    """Hits the route that did the most damage last wave.
    Falls back to a random route in wave 1 or if nothing got through."""
    name = "adaptive"

    def __init__(self, seed=None):
        super().__init__(seed)
        self.damage_by_route = None

    def plan_wave(self, state):
        if self.damage_by_route is None or max(self.damage_by_route) == 0:
            self.route = self.rng.randrange(len(state.routes))
            return

        best = max(self.damage_by_route)
        candidates = [route_id for route_id, value in enumerate(self.damage_by_route)
                      if value == best]
        self.route = self.rng.choice(candidates)

    def choose_route(self, state, unit_index):
        return self.route

ALL_INTRUDERS = {
    cls.name: cls
    for cls in (RandomIntruder, StackIntruder, SpreadIntruder,
                WeakestRouteIntruder, AdaptiveIntruder)
}

# The Shield learns against these ...
TRAINING_INTRUDERS = [RandomIntruder, StackIntruder, SpreadIntruder]
# ... and is only tested (never trained) against these.
HELD_OUT_INTRUDERS = [WeakestRouteIntruder, AdaptiveIntruder]
