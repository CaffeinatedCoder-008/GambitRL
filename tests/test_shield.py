from agents.shield import END_DEPLOYMENT, PLACE, ShieldAgent
from environment.state import Phase


def test_fresh_state_and_actions(game):
    agent = ShieldAgent(game, seed=0)
    assert agent.get_state(game) == (6, 4, *([0] * 10), 3, 1)
    assert len(agent.slots) == 10
    # 10 slots x 2 tower types + END
    assert len(agent.get_valid_actions(game)) == 21


def test_state_records_tower_type_on_its_slot(game):
    agent = ShieldAgent(game, seed=0)
    agent.apply_action(game, (PLACE, "Tank", (1, 2)))
    state = agent.get_state(game)
    layout = state[2:12]
    assert layout[agent.slots.index((1, 2))] == 2          # 2 = Tank
    assert sum(1 for code in layout if code) == 1


def test_cap_removes_actions_the_shield_cannot_use(game):
    agent = ShieldAgent(game, seed=0)
    agent.apply_action(game, (PLACE, "Tank", (1, 2)))
    agent.apply_action(game, (PLACE, "Tank", (5, 1)))
    assert agent.get_valid_actions(game) == [(END_DEPLOYMENT,)]


def test_end_deployment_hands_over_the_turn(game):
    agent = ShieldAgent(game, seed=0)
    assert agent.apply_action(game, (END_DEPLOYMENT,))[0]
    assert game.phase == Phase.INTRUDER_DEPLOYMENT


def test_greedy_choice_follows_the_q_table(game):
    agent = ShieldAgent(game, seed=0, epsilon=0)
    state = agent.get_state(game)
    best = (PLACE, "Tank", (1, 2))
    agent.q_table[(state, best)] = 5.0
    actions = agent.get_valid_actions(game)
    assert all(agent.choose_action(state, actions) == best for _ in range(20))


def test_update_moves_the_value_towards_the_target(game):
    agent = ShieldAgent(game, seed=0, alpha=0.1)
    state = agent.get_state(game)
    action = (PLACE, "Flash", (1, 2))
    agent.update(state, action, 1.0, None, [], done=True)
    assert abs(agent.get_q(state, action) - 0.1) < 1e-9
