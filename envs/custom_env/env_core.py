"""light_mappo EnvCore adapter for three-AGV wing transport."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from envs.custom_env.wing_transport_env import WingTransportEnv


class EnvCore(object):
    """Custom environment core expected by light_mappo wrappers."""

    def __init__(self):
        project_root = Path(__file__).resolve().parents[2]
        config_path = os.environ.get('WING_CONFIG_PATH', str(project_root / 'configs' / 'wing_three_agv_real_aligned.yaml'))
        scenario_name = os.environ.get('WING_SCENARIO')
        self.env = WingTransportEnv(config_path=config_path, scenario_name=scenario_name, seed=0)
        self.agent_num = self.env.agent_num
        self.obs_dim = self.env.obs_dim
        self.action_dim = self.env.action_dim
        self.state_dim = self.env.state_dim
        self.physical_action_low = self.env.action_low
        self.physical_action_high = self.env.action_high
        # MAPPO's Gaussian Box policy is unbounded; expose a normalized policy
        # interface and map it smoothly to physical chassis velocity commands.
        self.action_low = -np.ones(self.env.action_dim, dtype=np.float32)
        self.action_high = np.ones(self.env.action_dim, dtype=np.float32)
        print(
            f'[WingTransportEnv] agent_num={self.agent_num} obs_dim={self.obs_dim} '
            f'share_obs_dim={self.state_dim} action_dim={self.action_dim} scenario={self.env.scenario.name}'
        )

    def reset(self):
        obs = self.env.reset()
        assert obs.shape == (self.agent_num, self.obs_dim), obs.shape
        return [obs[i].copy() for i in range(self.agent_num)]

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        assert actions.shape == (self.agent_num, self.action_dim), actions.shape
        env_actions = self._policy_to_physical_action(actions)
        obs, reward, done, info = self.env.step(env_actions)
        assert obs.shape == (self.agent_num, self.obs_dim), obs.shape
        assert reward.shape == (self.agent_num, 1), reward.shape
        assert done.shape == (self.agent_num,), done.shape
        return [
            [obs[i].copy() for i in range(self.agent_num)],
            [reward[i].copy() for i in range(self.agent_num)],
            [bool(done[i]) for i in range(self.agent_num)],
            info,
        ]

    def _policy_to_physical_action(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if getattr(self.env, 'residual_enabled', False) or getattr(self.env, 'parameter_enabled', False):
            return actions.astype(np.float32)
        bounded = np.tanh(actions)
        return bounded * self.physical_action_high

    def seed(self, seed):
        self.env.seed(int(seed))
        self.env.reset()
