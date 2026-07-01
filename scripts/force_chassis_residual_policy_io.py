#!/usr/bin/env python3
"""Checkpoint IO helpers for chassis-only residual policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn


class ResidualPolicyNetwork(nn.Module):
    """Small per-agent residual actor producing raw residual actions."""

    def __init__(self, obs_dim: int, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def _json_default(value: Any) -> Any:
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_residual_policy_checkpoint(
    policy: ResidualPolicyNetwork,
    seed: int,
    seed_dir: str | Path,
    train_steps: int,
    config: dict[str, Any],
) -> Path:
    seed_path = Path(seed_dir)
    seed_path.mkdir(parents=True, exist_ok=True)
    full_config = dict(config)
    full_config.update({
        'seed': int(seed),
        'train_steps': int(train_steps),
        'obs_dim': int(policy.obs_dim),
        'action_dim': int(policy.action_dim),
        'hidden_dim': int(policy.hidden_dim),
        'control_mode': full_config.get('control_mode', 'residual'),
        'delta_v_max': float(full_config.get('delta_v_max', 0.03)),
        'delta_w_max': float(full_config.get('delta_w_max', 0.08)),
        'base_policy': full_config.get('base_policy', 'payload_rule'),
        'slide_action_enabled': bool(full_config.get('slide_action_enabled', False)),
    })
    ckpt_path = seed_path / 'residual_policy.pt'
    torch.save({
        'model_state_dict': policy.state_dict(),
        'config': full_config,
    }, ckpt_path)
    with (seed_path / 'config.json').open('w', encoding='utf-8') as f:
        json.dump(full_config, f, indent=2, sort_keys=True, default=_json_default)
        f.write('\n')
    return ckpt_path


def load_residual_policy_checkpoint(path: str | Path, map_location: str | torch.device = 'cpu') -> tuple[ResidualPolicyNetwork, dict[str, Any]]:
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location)
    config = dict(payload['config'])
    policy = ResidualPolicyNetwork(
        obs_dim=int(config['obs_dim']),
        action_dim=int(config.get('action_dim', 2)),
        hidden_dim=int(config.get('hidden_dim', 64)),
    )
    policy.load_state_dict(payload['model_state_dict'])
    policy.eval()
    return policy, config


def save_checkpoint_manifest(
    output_dir: str | Path,
    checkpoint_paths: dict[str, str],
    force_reward_weights_source: str,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(seed) for seed in checkpoint_paths)
    manifest = {
        'checkpoint_ready': seeds == [0, 1, 2] and all(checkpoint_paths.get(str(s)) for s in (0, 1, 2)),
        'seeds': seeds,
        'seed_checkpoints': {str(seed): checkpoint_paths[str(seed)] for seed in seeds},
        'control_mode': 'residual',
        'action_dim': 2,
        'delta_v_max': 0.03,
        'delta_w_max': 0.08,
        'base_policy': 'payload_rule',
        'slide_action_enabled': False,
        'force_reward_weights_source': force_reward_weights_source,
    }
    path = output / 'checkpoint_manifest.json'
    with path.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    return path
