import random
from environment.entities import Tower, Intruder
from environment.state import Phase

def deploy_tower(state, tower_type, position):
    if state.phase != Phase.SHIELD_DEPLOYMENT:
        return False, "Not Shield Deployment turn"

    if tower_type not in Tower.TOWER_CONFIGS:
        return False, "Invalid tower type"

    config = Tower.TOWER_CONFIGS[tower_type]

    if not is_valid_placement(state, position):
        return False, "Invalid placement position"

    if state.shield_budget < config["cost"]:
        return False, "Insufficient Budget"

    tower = Tower(
        name=tower_type,
        position=position,
        cost=config["cost"],
        max_health=config["health"],
        damage=config["damage"],
        attack_range=config["range"],
        attack_interval=config["attack_interval"]
    )

    state.towers.append(tower)
    state.shield_budget -= config["cost"]

    return True, tower

def deploy_tower(state, tower_type, position):
    if state.phase != Phase.SHIELD_DEPLOYMENT:
        return False, "Not Shield Deployment turn"

    if tower_type not in Tower.TOWER_CONFIGS:
        return False, "Invalid tower type"

    config = Tower.TOWER_CONFIGS[tower_type]

    if not is_valid_placement(state, position):
        return False, "Invalid placement position"

    if state.shield_budget < config["cost"]:
        return False, "Insufficient Budget"

    if state.shield_wave_spending + config["cost"] > state.shield_wave_spending_cap:
        return False, "Shield wave spending cap exceeded"

    tower = Tower(
        name=tower_type,
        position=position,
        cost=config["cost"],
        max_health=config["health"],
        damage=config["damage"],
        attack_range=config["range"],
        attack_interval=config["attack_interval"]
    )

    state.towers.append(tower)
    state.shield_budget -= config["cost"]
    state.shield_wave_spending += config["cost"]

    return True, tower

def is_valid_placement(state, position):
    row, col = position
    rows, cols = state.dimensions

    if not (0 <= row < rows and 0 <= col < cols):
        return False

    if position in state.obstacles:
        return False

    if position in state.route_cells:
        return False

    if any(tower.position == position and tower.is_alive for tower in state.towers):
        return False

    neighbours = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1)
    ]

    if not any(cell in state.route_cells for cell in neighbours):
        return False

    return True

def deploy_intruder(state, intruder_type, route_id):
    if state.phase != Phase.INTRUDER_DEPLOYMENT:
        return False, "Not Intruder Deployment turn"

    if intruder_type not in Intruder.INTRUDER_CONFIGS:
        return False, "Invalid intruder type"

    config = Intruder.INTRUDER_CONFIGS[intruder_type]

    if route_id not in range(len(state.routes)):
        return False, "Invalid route"

    if state.intruder_budget < config["cost"]:
        return False, "Insufficient Budget"

    if state.wave_spending + config["cost"] > state.wave_spending_cap:
        return False, "Wave spending cap exceeded"

    intruder = Intruder(
        name=intruder_type,
        route_id=route_id,
        cost=config["cost"],
        max_health=config["health"],
        damage=config["damage"],
        attack_interval=config["attack_interval"],
        steps_per_turn=config["steps_per_turn"],
        base_damage=config.get("base_damage", 1)
    )

    state.intruders.append(intruder)
    state.intruder_budget -= config["cost"]
    state.wave_spending += config["cost"]

    return True, intruder

def move_intruder(state, intruder):
    route = state.routes[intruder.route_id]

    if intruder.reached_base:
        return False, "Intruder has already reached the base"

    for _ in range(intruder.steps_per_turn):
        if intruder.path_index >= len(route) - 1:
            intruder.reached_base = True
            return True, "Intruder reached the base"

        intruder.path_index += 1

        if intruder.path_index == len(route) - 1:
            intruder.reached_base = True
            state.base_health -= intruder.base_damage
            state.base_damage_by_route[intruder.route_id] += intruder.base_damage
            return True, "Intruder reached the base"

    return True, "Intruder moved successfully"

def tower_in_range(state, tower, intruder):
    intruder_position = state.routes[intruder.route_id][intruder.path_index]

    tower_row, tower_col = tower.position
    intruder_row, intruder_col = intruder_position

    distance = (
        (tower_row - intruder_row) ** 2 +
        (tower_col - intruder_col) ** 2
    ) ** 0.5

    return distance <= tower.attack_range

def attack_intruder(state, tower, rng):
    if not tower.is_alive or tower.cooldown > 0:
        return False, "Tower cannot attack"

    targets = [
        intruder for intruder in state.intruders
        if intruder.is_alive
        and not intruder.reached_base
        and tower_in_range(state, tower, intruder)
    ]

    if not targets:
        return False, "No intruder in range"

    target = max(
        targets,
        key=lambda intruder: intruder.path_index
    )

    tower.cooldown = tower.attack_interval

    if rng.random() >= state.hit_chance:
        return False, "Attack missed"

    for _ in range(tower.shots_per_turn):
        target.health -= tower.damage

        if not target.is_alive:
            break

    return True, "Attack successful"

def attack_tower(state, intruder):
    if not intruder.is_alive or intruder.reached_base:
        return False, "Intruder cannot attack"

    if intruder.cooldown > 0:
        return False, "Intruder is on cooldown"

    position = state.routes[intruder.route_id][intruder.path_index]

    for tower in state.towers:
        if not tower.is_alive:
            continue

        distance = (
            abs(position[0] - tower.position[0]) +
            abs(position[1] - tower.position[1])
        )

        if distance <= intruder.attack_range:
            for _ in range(intruder.attacks_per_turn):
                tower.health -= intruder.damage

                if not tower.is_alive:
                    break

            intruder.cooldown = intruder.attack_interval

            return True, "Tower attacked successfully"

    return False, "No tower in attack range"

def update_cooldowns(state):
    for tower in state.towers:
        if tower.cooldown > 0:
            tower.cooldown -= 1

    for intruder in state.intruders:
        if intruder.cooldown > 0:
            intruder.cooldown -= 1

def remove_finished_intruders(state):
    state.intruders = [
        intruder for intruder in state.intruders
        if intruder.is_alive and not intruder.reached_base
    ]

def combat_tick(state, rng):
    """One step of combat. Both resolve_wave and the pygame renderer use this,
    so training games and human games follow exactly the same rules.
    Returns True while the wave is still in progress."""
    for tower in state.towers:
        attack_intruder(state, tower, rng)

    remove_finished_intruders(state)

    if not state.intruders:
        return False

    for intruder in state.intruders:
        attack_tower(state, intruder)

    for intruder in state.intruders:
        move_intruder(state, intruder)

    remove_finished_intruders(state)
    update_cooldowns(state)

    return bool(state.intruders) and state.base_health > 0

def resolve_wave(state, rng=None):
    if state.phase != Phase.WAVE_RESOLUTION:
        return False, "Not Wave Resolution phase"

    if rng is None:
        rng = state.rng

    while combat_tick(state, rng):
        pass

    state.phase = Phase.EPISODE_STATUS

    return True, "Wave resolved"

def check_episode_status(state):
    if state.base_health <= 0:
        return "Intruder wins"

    if state.wave_number >= state.max_waves:
        return "Shield wins"

    minimum_intruder_cost = min(
        config["cost"] for config in Intruder.INTRUDER_CONFIGS.values()
    )

    if state.intruder_budget < minimum_intruder_cost:
        return "Shield wins"

    return "Continue"

def start_next_wave(state):
    if state.phase != Phase.EPISODE_STATUS:
        return False, "Wave has not finished resolving"

    result = check_episode_status(state)

    if result != "Continue":
        state.phase = Phase.TERMINAL
        return False, result

    state.wave_number += 1
    state.intruders.clear()
    state.wave_spending = 0
    state.shield_wave_spending = 0

    state.wave_spending_cap = int(
        state.epsilon * state.initial_intruder_budget
    )

    state.phase = Phase.SHIELD_DEPLOYMENT

    return True, "Next wave started"
