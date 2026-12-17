from environment.entities import Tower
from environment.mechanics import (check_episode_status, deploy_intruder, deploy_tower,
                                   resolve_wave, start_next_wave)
from environment.state import Phase


def send(game, route_ids):
    game.phase = Phase.INTRUDER_DEPLOYMENT
    for route_id in route_ids:
        ok, message = deploy_intruder(game, "Melee", route_id)
        assert ok, message
    game.phase = Phase.WAVE_RESOLUTION


def test_starting_values(game):
    assert game.shield_budget == 180
    assert game.intruder_budget == 125
    assert game.base_health == 75


def test_shield_wave_cap_blocks_extra_tower(game):
    assert deploy_tower(game, "Tank", (1, 2))[0]
    assert deploy_tower(game, "Tank", (5, 1))[0]          # 100 of the 125 cap used
    ok, message = deploy_tower(game, "Flash", (1, 5))     # would make 130
    assert not ok and "cap" in message.lower()
    assert game.shield_budget == 80                       # the refused tower cost nothing


def test_shield_cap_resets_each_wave(game):
    deploy_tower(game, "Tank", (1, 2))
    game.phase = Phase.EPISODE_STATUS
    assert start_next_wave(game)[0]
    assert game.shield_wave_spending == 0
    assert deploy_tower(game, "Tank", (5, 1))[0]


def test_start_next_wave_needs_episode_status(game):
    assert game.phase == Phase.SHIELD_DEPLOYMENT
    assert not start_next_wave(game)[0]


def test_unopposed_intruders_damage_base_per_route(game):
    send(game, [0])
    resolve_wave(game)
    assert game.base_health == 50
    assert game.base_damage_by_route == [25, 0, 0]

    assert start_next_wave(game)[0]
    assert game.base_damage_by_route == [0, 0, 0]         # reset for the new wave


def test_tower_stops_a_single_intruder_when_hits_are_guaranteed(game):
    game.hit_chance = 1.0
    deploy_tower(game, "Tank", (5, 1))                    # covers route 1
    send(game, [1])
    resolve_wave(game)
    assert game.base_health == 75


def test_no_damage_when_every_shot_misses(game):
    game.hit_chance = 0.0
    deploy_tower(game, "Tank", (5, 1))
    send(game, [1])
    resolve_wave(game)
    assert game.base_health == 50


def test_intruder_spending_cap(game):
    game.phase = Phase.INTRUDER_DEPLOYMENT
    sent = 0
    while deploy_intruder(game, "Melee", 0)[0]:
        sent += 1
    assert sent == 3                                      # 95 coin cap / 25 per unit


def test_shield_wins_when_intruder_is_out_of_money(game):
    game.intruder_budget = 0
    assert check_episode_status(game) == "Shield wins"
