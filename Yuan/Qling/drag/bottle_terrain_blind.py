"""Ablation: terrain-BLIND policy on the terrain bank.

Constraint layer unchanged (per-env field tables, map-based); the
OBSERVATION drops every field-derived extra -- no preview strip, no
goal-site fields. The policy senses terrain only the way a
contact-driven controller would: through the object's own settled
attitude in the base observation. Measures how much terrain knowledge
the POLICY (vs the constraint layer) actually needs.
"""
from __future__ import annotations

from .bottle_env import BottleCompareEnv
from .bottle_terrain_env import BottleTerrainEnv


class BottleTerrainBlindEnv(BottleTerrainEnv):

    OBS_DIM = 35

    def _obs(self):
        return BottleCompareEnv._obs(self)
