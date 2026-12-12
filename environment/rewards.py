def intruder_wave_reward(base_damage, shield_spent, intruder_spent, state, lam=0.1):
    damage_fraction = base_damage / state.base_max_health
    shield_fraction = shield_spent / state.initial_shield_budget
    intruder_fraction = intruder_spent / state.initial_intruder_budget

    return damage_fraction + lam * (shield_fraction - intruder_fraction)

def shield_wave_reward(base_damage, shield_spent, intruder_spent, state, lam=0.1):
    """Zero-sum: the Shield gets exactly the negative of the Intruder's reward."""
    return -intruder_wave_reward(base_damage, shield_spent, intruder_spent, state, lam)

def terminal_reward(result):
    """End-of-episode bonus for each side: (shield, intruder)."""
    if result == "Shield wins":
        return 1.0, -1.0
    if result == "Intruder wins":
        return -1.0, 1.0
    return 0.0, 0.0
