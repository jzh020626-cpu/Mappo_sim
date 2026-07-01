"""Continuous-action wrapper for light_mappo custom EnvCore."""

import gym
from gym import spaces
import numpy as np
from envs.custom_env.env_core import EnvCore


class ContinuousActionEnv(object):
    """Wrap EnvCore into the per-agent Box spaces expected by light_mappo."""

    def __init__(self):
        self.env = EnvCore()
        self.num_agent = self.env.agent_num
        self.signal_obs_dim = self.env.obs_dim
        self.signal_action_dim = self.env.action_dim
        self.discrete_action_input = False
        self.movable = True
        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []
        action_low = getattr(self.env, 'action_low', -np.inf * np.ones(self.signal_action_dim, dtype=np.float32))
        action_high = getattr(self.env, 'action_high', np.inf * np.ones(self.signal_action_dim, dtype=np.float32))
        action_low = np.asarray(action_low, dtype=np.float32)
        action_high = np.asarray(action_high, dtype=np.float32)
        share_obs_dim = 0
        for _agent in range(self.num_agent):
            self.action_space.append(spaces.Box(low=action_low, high=action_high, shape=(self.signal_action_dim,), dtype=np.float32))
            share_obs_dim += self.signal_obs_dim
            self.observation_space.append(
                spaces.Box(low=-np.inf, high=+np.inf, shape=(self.signal_obs_dim,), dtype=np.float32)
            )
        self.share_observation_space = [
            spaces.Box(low=-np.inf, high=+np.inf, shape=(share_obs_dim,), dtype=np.float32)
            for _ in range(self.num_agent)
        ]

    def step(self, actions):
        obs, rews, dones, infos = self.env.step(actions)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        obs = self.env.reset()
        return np.stack(obs)

    def close(self):
        pass

    def render(self, mode='rgb_array'):
        return None

    def seed(self, seed):
        self.env.seed(seed)
