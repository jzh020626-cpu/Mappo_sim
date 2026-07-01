"""Registry for ISCC-aligned baselines and project-internal variants.

The formal baseline names follow the ISCC paper baseline families. Project
learned variants are tracked separately so they are not accidentally reported as
established baselines.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


FORMAL_ISCC_BASELINES = (
    'Traditional MAPPO',
    'MADDPG',
    'COMA',
    'Virtual Structure',
    'Leader-Follower',
)

_REQUIRED_FIELDS = (
    'name',
    'category',
    'is_iscc_aligned',
    'source_in_iscc',
    'implemented',
    'reportable',
    'adapter_type',
    'action_space',
    'observation_space',
    'uses_force_proxy',
    'uses_slide_action',
    'uses_training',
    'status',
    'notes',
)

_BASELINES: list[dict[str, Any]] = [
    {
        'name': 'Traditional MAPPO',
        'category': 'learning_based',
        'is_iscc_aligned': True,
        'source_in_iscc': 'learning-based baseline',
        'implemented': True,
        'reportable': True,
        'adapter_type': 'existing_direct_mappo_result',
        'action_space': 'continuous chassis velocity [v, omega]',
        'observation_space': 'default wing transport observation without role/force reward structure',
        'uses_force_proxy': False,
        'uses_slide_action': False,
        'uses_training': True,
        'status': 'existing_direct_mappo_failed_exploration',
        'notes': 'Existing 20k direct MAPPO result can be cited as the ordinary MAPPO baseline; it must not be confused with residual or parameter MAPPO variants.',
    },
    {
        'name': 'MADDPG',
        'category': 'learning_based',
        'is_iscc_aligned': True,
        'source_in_iscc': 'learning-based baseline',
        'implemented': False,
        'reportable': False,
        'adapter_type': 'payload_transport_maddpg_adapter_needed',
        'action_space': 'continuous chassis velocity [v, omega]',
        'observation_space': 'local observations plus centralized critic state required',
        'uses_force_proxy': False,
        'uses_slide_action': False,
        'uses_training': True,
        'status': 'needs_implementation',
        'notes': 'No MADDPG implementation is present in the current light_mappo repository; do not fabricate results.',
    },
    {
        'name': 'COMA',
        'category': 'learning_based',
        'is_iscc_aligned': True,
        'source_in_iscc': 'learning-based baseline',
        'implemented': False,
        'reportable': False,
        'adapter_type': 'discrete_action_adapter_needed',
        'action_space': 'discrete adapter over speed/yaw increments would be needed',
        'observation_space': 'local observations plus centralized counterfactual critic state required',
        'uses_force_proxy': False,
        'uses_slide_action': False,
        'uses_training': True,
        'status': 'continuous_action_incompatibility_possible',
        'notes': 'COMA is normally formulated for discrete actions; current chassis command is continuous, so a documented discrete adapter is needed before reporting.',
    },
    {
        'name': 'Virtual Structure',
        'category': 'model_based_formation',
        'is_iscc_aligned': True,
        'source_in_iscc': 'kinematic model-based baseline',
        'implemented': True,
        'reportable': True,
        'adapter_type': 'payload_virtual_structure',
        'action_space': 'continuous chassis velocity [v, omega]',
        'observation_space': 'payload path and support target errors',
        'uses_force_proxy': 'diagnostic_only',
        'uses_slide_action': False,
        'uses_training': False,
        'status': 'implemented',
        'notes': 'Payload is treated as a virtual rigid body; support targets are generated from wing pose and q_i offsets. This maps the existing payload rule controller to the formal Virtual Structure baseline.',
    },
    {
        'name': 'Leader-Follower',
        'category': 'model_based_formation',
        'is_iscc_aligned': True,
        'source_in_iscc': 'kinematic model-based baseline',
        'implemented': True,
        'reportable': True,
        'adapter_type': 'payload_leader_follower',
        'action_space': 'continuous chassis velocity [v, omega]',
        'observation_space': 'leader path reference and follower relative offsets',
        'uses_force_proxy': 'diagnostic_only',
        'uses_slide_action': False,
        'uses_training': False,
        'status': 'implemented',
        'notes': 'Tracer2 is the default virtual leader; followers track leader-relative offsets instead of independently using all global support targets.',
    },
]

_INTERNAL_VARIANTS: list[dict[str, Any]] = [
    {'name': 'Payload Rule Controller', 'category': 'internal_reference', 'status': 'maps_to_virtual_structure_when q_i payload targets are used'},
    {'name': 'BC Actor', 'category': 'imitation_reference', 'status': 'diagnostic reference, not an ISCC formal baseline'},
    {'name': 'Tuned Tiny Residual MAPPO', 'category': 'learned_variant', 'status': 'current safest project learned candidate, not a formal baseline'},
    {'name': 'Parameter MAPPO', 'category': 'diagnostic_learned_variant', 'status': 'weak/saturated diagnostic variant, not a formal baseline'},
    {'name': 'Slow Parameter MAPPO', 'category': 'diagnostic_learned_variant', 'status': 'stable but not better, not a formal baseline'},
    {'name': 'Fixed Gain Sweep', 'category': 'diagnostic_controller_tuning', 'status': 'ablation, not a formal baseline'},
]


def get_baseline_registry() -> list[dict[str, Any]]:
    """Return a validated copy of the formal ISCC-aligned baseline registry."""
    registry = deepcopy(_BASELINES)
    names = [entry['name'] for entry in registry]
    if tuple(names) != FORMAL_ISCC_BASELINES:
        raise ValueError(f'formal baseline order/name mismatch: {names}')
    for entry in registry:
        missing = [field for field in _REQUIRED_FIELDS if field not in entry]
        if missing:
            raise ValueError(f'{entry.get("name", "<unknown>")} missing fields {missing}')
    return registry


def get_internal_variant_registry() -> list[dict[str, Any]]:
    """Return project-specific learned variants and diagnostic references."""
    return deepcopy(_INTERNAL_VARIANTS)


def registry_by_name() -> dict[str, dict[str, Any]]:
    """Return formal baseline registry keyed by baseline name."""
    return {entry['name']: entry for entry in get_baseline_registry()}


def implemented_model_based_names() -> list[str]:
    """Return implemented reportable model-based baseline names."""
    return [
        entry['name']
        for entry in get_baseline_registry()
        if entry['implemented'] and entry['reportable'] and entry['category'] == 'model_based_formation'
    ]


def write_registry_yaml(path: str | Path) -> None:
    """Write formal and internal baseline registries to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        'formal_iscc_baselines': get_baseline_registry(),
        'project_internal_variants': get_internal_variant_registry(),
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
