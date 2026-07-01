"""ISCC-aligned baseline adapters for wing transport."""

from envs.custom_env.baselines.virtual_structure import VirtualStructureBaseline
from envs.custom_env.baselines.leader_follower import LeaderFollowerBaseline

__all__ = ['VirtualStructureBaseline', 'LeaderFollowerBaseline']
