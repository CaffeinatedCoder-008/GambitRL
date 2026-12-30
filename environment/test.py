import numpy as np
from agents.scripted import TRAINING_INTRUDERS
from environment.gym_env import GambitRLEnv
from config import load_map, INTRUDER_SEED_OFFSET
from environment.state import GameState, Phase
from environment.rewards import terminal_reward, shield_wave_reward
from environment.mechanics import start_next_wave, resolve_wave
from agents.shield import ShieldAgent

env = GambitRLEnv()
test_cases = [(seed, intruder) for seed in range(50) for intruder in TRAINING_INTRUDERS]
routes, obstacles = load_map()
agent = ShieldAgent(game_state=GameState(routes, obstacles, seed=1))

def play_training_episode(agent, intruder, seed):
    game = GameState(routes, obstacles, seed)
    pending = None
    log = []

    for _ in range(1000):
        if game.phase == Phase.SHIELD_DEPLOYMENT:
            state = agent.get_state(game)
            valid_actions = agent.get_valid_actions(game)
            action = agent.choose_action(state, valid_actions)

            if pending is not None:
                agent.update(*pending, state, valid_actions, done=False)
                log.append((*pending, state, False))
            agent.apply_action(game, action)
            pending = (state, action, 0.0)

        elif game.phase == Phase.INTRUDER_DEPLOYMENT:
            intruder.act(game)

        elif game.phase == Phase.WAVE_RESOLUTION:
            health = game.base_health
            shield_spending = game.shield_wave_spending
            intruder_spending = game.wave_spending

            resolve_wave(game, game.rng)
            intruder.damage_by_route = list(game.base_damage_by_route)

            damage = health - max(0, game.base_health)
            reward = shield_wave_reward(damage, shield_spending, intruder_spending, game)

            state, action, _ = pending
            pending = (state, action, reward)

        elif game.phase == Phase.EPISODE_STATUS:
            success, message = start_next_wave(game)
            if not success:
                state, action, reward = pending
                reward += terminal_reward(message)[0]
                agent.update(state, action, reward, None, [], done=True)
                log.append((state,action,reward, None, True))
                return message == "Shield wins", log

    raise RuntimeError("Episode did not finish")


def to_obs(state):
    obs = np.array(state, dtype=np.int64)
    obs[-1] -= 1
    return np.clip(obs, 0, env.observation_space.nvec - 1)


for seed, intruder_class in test_cases:
    intruder = intruder_class(seed + INTRUDER_SEED_OFFSET)
    _, recorded_log = play_training_episode(agent, intruder, seed)

    env.reset(seed=seed, options={"intruder_class": intruder_class})

    for step_i, (state, action, reward, next_state, done) in enumerate(recorded_log):
        index = env.action_to_index[action]
        new_obs, new_reward, terminated, truncated, new_info = env.step(index)

        assert abs(new_reward - reward) < 1e-9, \
            f"reward mismatch: seed={seed}, intr={intruder_class.__name__}, step={step_i}: {new_reward} != {reward}"
        assert terminated == done, \
            f"terminated mismatch: seed={seed}, intr={intruder_class.__name__}, step={step_i}"
        if next_state is not None:
            expected = to_obs(next_state)
            assert np.array_equal(new_obs, expected), \
                f"obs mismatch: seed={seed}, intr={intruder_class.__name__}, step={step_i}: {new_obs} != {expected}"

print(f"all {len(test_cases)} episodes matched")