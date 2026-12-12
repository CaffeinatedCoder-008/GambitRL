import random
from enum import Enum, auto

type Position = tuple[int, int]

class Phase(Enum):
    SHIELD_DEPLOYMENT = auto()
    INTRUDER_DEPLOYMENT = auto()
    WAVE_RESOLUTION = auto()
    EPISODE_STATUS = auto()
    TERMINAL = auto()

class GameState:

    def __init__(
        self,
        routes: list[list[Position]],
        obstacles: set[Position],
        seed = None
    ):

        self.dimensions = (7, 7)
        self.spawn = (0, 0)
        self.base_position = (6, 6)
        self.base_max_health = 75
        self.base_health = self.base_max_health

        self.routes = [list(route) for route in routes]
        self.obstacles = set(obstacles)

        self.route_cells = {coord for route in self.routes for coord in route}

        self.towers = []
        self.intruders = []

        self.shield_budget = 180
        self.initial_shield_budget = self.shield_budget

        self.intruder_budget = 125
        self.initial_intruder_budget = self.intruder_budget

        self.wave_number = 1
        self.max_waves = 10

        self.phase = Phase.SHIELD_DEPLOYMENT
        self.current_route_index = 0

        self.epsilon = 0.76
        self.rng = random.Random(seed)
        self.hit_chance = 0.8

        self.shield_kappa = 0.7
        self.shield_wave_spending = 0
        self.shield_wave_spending_cap = int(self.shield_kappa * self.shield_budget)

        self.wave_spending = 0
        self.wave_spending_cap = int(self.epsilon * self.initial_intruder_budget)
        self.base_damage_by_route = [0] * len(routes)

    @property
    def done(self):
        return self.phase == Phase.TERMINAL
