from dataclasses import dataclass
from typing import Optional

Position = tuple[int, int]

@dataclass
class Tower:

    name: str
    position: Position

    cost: int

    max_health: int
    health: Optional[int] = None

    damage: int = 0
    attack_range: float = 1.0
    shots_per_turn: int = 1
    attack_interval: int = 1

    cooldown: int = 0

    def __post_init__(self):
        if self.health is None:
            self.health = self.max_health

    @property
    def is_alive(self):
        return self.health > 0

    TOWER_CONFIGS = {
        "Flash": {
            "cost": 30,
            "health": 45,
            "range": 1,
            "damage": 15,
            "attack_interval": 1
        },

        "Tank": {
            "cost": 50,
            "health": 90,
            "range": 1,
            "damage": 30,
            "attack_interval": 2
        }
    }

@dataclass
class Intruder:

    name: str

    route_id: int
    path_index: int = 0

    cost: int = 0

    max_health: int = 50
    health: Optional[int] = None

    damage: int = 0
    attack_range: int = 1
    attacks_per_turn: int = 1
    attack_interval: int = 1

    steps_per_turn: int = 1

    cooldown: int = 0
    reached_base: bool=False
    base_damage:int=1

    INTRUDER_CONFIGS = {
        "Melee": {
            "cost": 25,
            "health": 30,
            "damage": 10,
            "attack_interval": 1,
            "steps_per_turn": 1,
            "base_damage": 25
        }
    }

    def __post_init__(self):
        if self.health is None:
            self.health = self.max_health

    @property
    def is_alive(self):
        return self.health > 0
