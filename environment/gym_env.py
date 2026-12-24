import gymnasium as gym
import numpy as np
from gymnasium import spaces
from environment.state import GameState
from environment.map_generator import generate_map
from environment.rewards import shield_wave_reward,terminal_reward
from environment.mechanics import resolve_wave,start_next_wave
from agents.shield import ShieldAgent
from agents.scripted import TRAINING_INTRUDERS
from config import MAP_SEED,INTRUDER_SEED_OFFSET

class GambitRLEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.action_space = spaces.Discrete(21)

        self.observation_space = spaces.MultiDiscrete(
            [7, 5] + [3] * 10 + [4, 5]
        )

        self.action_map = None
        self.action_to_index = None

        self.agent = None
        self.game = None
        self.intruder = None

    def _build_action_map(self,slots):
        action_map = []

        for cell in slots:
            for tower_type in ("Flash","Tank"):
                action_map.append(("PLACE",tower_type,cell))

        action_map.append(("END_DEPLOYMENT",))
        return action_map

    def _get_observation(self, game_state, agent):
        state = agent.get_state(game_state)

        observation = np.array(state, dtype=np.int64)

        # Gymnasium uses zero-based values.
        observation[-1] -= 1
        observation = np.clip(observation, 0, self.observation_space.nvec - 1)
        return observation

    def reset(self,seed=None, options = None):
        super().reset(seed=seed)

        routes,obstacles = generate_map(seed=MAP_SEED)
        self.game = GameState(routes,obstacles,seed=seed)
        self.agent = ShieldAgent(game_state=self.game,seed=seed)
        self.action_map = self._build_action_map(self.agent.slots)

        self.action_space = spaces.Discrete(len(self.action_map))

        self.action_to_index = {
            action: index
            for index, action in enumerate(self.action_map)}
        if options and "intruder_class" in options:
            intruder_class = options["intruder_class"]
        else:
            idx = self.np_random.integers(len(TRAINING_INTRUDERS))
            intruder_class = TRAINING_INTRUDERS[idx]

        self.intruder = intruder_class(seed + INTRUDER_SEED_OFFSET if seed is not None else None)
        
        action_mask = [False] * len(self.action_map)

        for action in self.agent.get_valid_actions(self.game):
            action_mask[self.action_to_index[action]] = True
        
        observation = self._get_observation(self.game,self.agent)
        info = {"action_mask": action_mask}

        return observation,info

    def step(self, action):

        if not isinstance(action, (int, np.integer)) or isinstance(action, (bool, np.bool_)):
            raise ValueError("Action must be an integer")

        if action < 0 or action >= len(self.action_map):
            raise ValueError("Action index out of range")

        action_mask = [False] * len(self.action_map)

        for valid_action in self.agent.get_valid_actions(self.game):
            action_mask[self.action_to_index[valid_action]] = True

        if not action_mask[action]:
            raise ValueError("Invalid action for current state")

        input_action = self.action_map[action]

        self.agent.apply_action(self.game, input_action)
        action_type = (
            input_action[0]
            if isinstance(input_action, (tuple, list))
            else input_action
        )

        if action_type == "PLACE":

            observation = self._get_observation(self.game,self.agent)

            reward = 0.0
            terminated = False
            truncated = False

            new_action_mask = [False] * len(self.action_map)

            for valid_action in self.agent.get_valid_actions(self.game):
                new_action_mask[self.action_to_index[valid_action]] = True

            info = {
                "action_mask": new_action_mask
            }

            return observation, reward, terminated, truncated, info


        self.intruder.act(self.game)

        # Record information before combat
        base_health_before = self.game.base_health

        shield_spend = self.game.shield_wave_spending
        intruder_spend = self.game.wave_spending

        # Resolve combat
        success, message = resolve_wave(
            self.game,
            self.game.rng
        )

        if not success:
            raise RuntimeError(message)

        base_health_after = max(0, self.game.base_health)

        damage = max(
            0,
            base_health_before - base_health_after
        )

        # Preserve route-specific damage before it gets reset
        damage_report = self.game.base_damage_by_route.copy()

        # Give feedback to AdaptiveIntruder
        if hasattr(self.intruder, "damage_by_route"):
            self.intruder.damage_by_route = damage_report


        reward = shield_wave_reward(
            damage,
            shield_spend,
            intruder_spend,
            self.game
        )

        # ----------------------------------
        # 7. Start next wave / check termination
        # ----------------------------------

        terminated = False

        success, result = start_next_wave(self.game)

        if not success:

            terminated = True

            reward += terminal_reward(result)[0]

            info = {
                "result": result
            }

        else:
            info = {}

        # ----------------------------------
        # 8. Generate action mask
        # ----------------------------------

        new_action_mask = [False] * len(self.action_map)

        if terminated:
            new_action_mask = [False] * len(self.action_map)
        else:
            for valid_action in self.agent.get_valid_actions(self.game):
                new_action_mask[self.action_to_index[valid_action]] = True

        info["action_mask"] = new_action_mask

        # ----------------------------------
        # 9. Return Gymnasium outputs
        # ----------------------------------

        observation = self._get_observation(self.game,self.agent)

        return observation, reward, terminated, False, info

