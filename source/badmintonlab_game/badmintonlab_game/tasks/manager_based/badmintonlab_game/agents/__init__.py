# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from rsl_rl.runners import on_policy_runner as _on_policy_runner

from .amp_ppo import AMPPPO

_on_policy_runner.AMPPPO = AMPPPO
__all__ = ["AMPPPO"]
