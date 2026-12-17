from agents.scripted import (ALL_INTRUDERS, AdaptiveIntruder, SpreadIntruder,
                             WeakestRouteIntruder)
from environment.mechanics import deploy_tower
from environment.state import Phase


def test_every_intruder_sends_a_full_wave_and_starts_combat(game):
    for name, intruder_class in ALL_INTRUDERS.items():
        game.intruders.clear()
        game.intruder_budget, game.wave_spending = 125, 0
        game.phase = Phase.INTRUDER_DEPLOYMENT
        deployed = intruder_class(seed=1).act(game)
        assert len(deployed) == 3, name
        assert game.phase == Phase.WAVE_RESOLUTION, name


def test_spread_uses_different_routes(game):
    game.phase = Phase.INTRUDER_DEPLOYMENT
    assert sorted(SpreadIntruder(seed=1).act(game)) == [0, 1, 2]


def test_weakest_attacks_the_undefended_route(game):
    deploy_tower(game, "Tank", (1, 2))                    # defends routes 0 and 2
    game.phase = Phase.INTRUDER_DEPLOYMENT
    assert WeakestRouteIntruder(seed=1).act(game) == [1, 1, 1]


def test_adaptive_returns_to_the_route_that_hurt(game):
    intruder = AdaptiveIntruder(seed=1)
    intruder.damage_by_route = [0, 25, 0]
    game.phase = Phase.INTRUDER_DEPLOYMENT
    assert intruder.act(game) == [1, 1, 1]
