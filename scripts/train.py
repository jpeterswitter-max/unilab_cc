#!/usr/bin/env python3
"""Training entry point for UniLab CC.

Usage:
    python scripts/train.py --robot go2 --task go2_walk_flat
    unilab-train --robot go2 --task go2_walk_flat  (if installed via pip)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from unilab_cc.cli import main as train_main

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UniLab CC Training")
    parser.add_argument("--robot", default="go2", help="Robot name")
    parser.add_argument("--task", default="go2_walk_flat", help="Task name")
    parser.add_argument("--num-envs", type=int, default=256, help="Number of environments")
    parser.add_argument("--total-steps", type=int, default=500, help="Training iterations")
    parser.add_argument("--device", default=None, help="Compute device")
    parser.add_argument("--log-root", default=None, help="Log directory root")

    args = parser.parse_args()
    train_main(**vars(args))
