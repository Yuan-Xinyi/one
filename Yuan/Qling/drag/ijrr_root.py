"""sys.path setup for importing the IJRR dirfrac-v2 codebase (read-only).

The dirfrac v2 environment (``dir_frac_action == 2``, basis-free null
projection + alpha_feas velocity budgeting) lives ONLY on the archived
branch ``rl-single-traj-clean``, currently checked out in the worktree
below. The main checkout at /home/lqin/one/Yuan/IJRR does NOT have it
(its env.py predates dirfrac). If the worktree ever disappears, check
out the branch somewhere and point IJRR_ROOT at it.

Nothing under IJRR_ROOT is ever modified from here; Qling code only
imports and subclasses.
"""
import os
import sys

# QLING_IJRR_ROOT overrides the path (a copy of the needed modules on another machine)
IJRR_ROOT = os.environ.get('QLING_IJRR_ROOT', '/home/lqin/one/Yuan/IJRR/.claude/worktrees/'
                           'vigilant-hertz-799b05')


def add_ijrr_path():
    if IJRR_ROOT not in sys.path:
        sys.path.insert(0, IJRR_ROOT)
