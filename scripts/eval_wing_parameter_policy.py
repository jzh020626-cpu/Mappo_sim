#!/usr/bin/env python3
"""Evaluate a saved controller-parameter MAPPO actor.

This is a thin wrapper around eval_wing_policy.py. It exists so parameter-mode
runs have a discoverable entry point while keeping checkpoint loading shared.
"""

from __future__ import annotations

from scripts.eval_wing_policy import main


if __name__ == '__main__':
    main()
