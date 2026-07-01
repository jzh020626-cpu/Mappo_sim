"""Payload Virtual Structure baseline.

This is a formal model-based formation baseline: the payload/wing is treated as
a rigid virtual structure, and every robot tracks the support target generated
from wing pose plus its q_i support offset. Force and slide states are recorded
only as diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from envs.custom_env.wing_rule_policy import WingRulePolicy


class VirtualStructureBaseline:
    """Virtual Structure adapter around the payload-centric rule controller."""

    metadata = {
        'name': 'Virtual Structure',
        'category': 'model_based_formation',
        'uses_training': False,
        'uses_force_reward': False,
        'uses_slide_action': False,
        'uses_force_proxy': 'diagnostic_only',
        'action_space': 'continuous chassis velocity [v, omega]',
    }

    def __init__(self, env: Any):
        self.env = env
        self._policy = WingRulePolicy(env)

    def reset(self) -> None:
        """Stateless baseline hook for evaluator symmetry."""
        self._policy = WingRulePolicy(self.env)

    def act(self) -> np.ndarray:
        """Return [v, omega] actions from the payload virtual structure law."""
        actions = self._policy.act()
        return np.asarray(actions, dtype=np.float32)
