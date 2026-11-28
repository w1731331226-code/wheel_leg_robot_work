"""Isolated takeoff-force variants of the classical jump controller.

These are development controls, not a calibrated target-height/landing model.
"""
import math
from types import FunctionType, SimpleNamespace

from wheelleg_warp.autonomy import world
import wheelleg_sim as sim


def force_variant(force_scale):
    """Keep motor limits and other phases; vary hardware takeoff force only."""
    scale = float(force_scale)
    if not math.isfinite(scale) or not 0 < scale <= world.hw.JUMP_FORCE_SCALE:
        raise ValueError('Takeoff force must be positive and no larger than the nominal scale')
    hardware = SimpleNamespace(**dict(vars(world.hw), JUMP_FORCE_SCALE=scale))
    return FunctionType(sim.control.__code__, dict(sim.control.__globals__, hw=hardware),
                        'scaled_jump_control', sim.control.__defaults__, sim.control.__closure__)
