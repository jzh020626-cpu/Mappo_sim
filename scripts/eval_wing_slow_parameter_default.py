#!/usr/bin/env python3
"""Slow parameter wrapper around eval_wing_parameter_default."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_wing_parameter_default import main


if __name__ == '__main__':
    main()
