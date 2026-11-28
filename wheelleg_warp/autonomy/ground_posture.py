"""Explicit ground-only posture references; development bounds are not capability certificates.

Lengths and roll are coupled by support geometry. This interface does not promise
that every accepted combination is physically achievable, or admit Step/Jump.
"""
import math
import numpy as np


class GroundPostureReference:
    minimum_length_m = .15
    maximum_difference_m = .05

    def __init__(self, lengths_m=(.15, .15), roll_rad=0.):
        lengths, roll = self._checked(lengths_m, roll_rad)
        self._lengths = lengths.copy()
        self._roll = roll
        self._target_lengths = lengths
        self._target_roll = roll

    @classmethod
    def _checked(cls, lengths_m, roll_rad):
        lengths = np.asarray(lengths_m, dtype=float)
        roll = float(roll_rad)
        if (lengths.shape != (2,) or not np.isfinite(lengths).all()
                or np.any(lengths < cls.minimum_length_m) or np.any(lengths > .30)
                or abs(lengths[0]-lengths[1]) > cls.maximum_difference_m+1e-12
                or not math.isfinite(roll) or abs(roll) > math.radians(5.)):
            raise ValueError(f'Ground leg length must be within [{cls.minimum_length_m}, 0.30] m, difference≤{100*cls.maximum_difference_m:g}cm, roll≤5deg')
        return lengths.copy(), roll

    @property
    def lengths_m(self):
        return self._lengths.copy()

    @property
    def roll_rad(self):
        return self._roll

    @property
    def target_lengths_m(self):
        return self._target_lengths.copy()

    @property
    def target_roll_rad(self):
        return self._target_roll

    def set_target(self, lengths_m, roll_rad=0.):
        lengths, roll = self._checked(lengths_m, roll_rad)
        self._target_lengths, self._target_roll = lengths, roll

    def validate_for(self, state):
        if (state.jp != 'DRIVE' or state.jp_pending or state.cmd_jump or state.cmd_jump_prepare
                or state.jp_takeoff_z != 0. or not state.hardware or state.lqr6 is None):
            raise ValueError('Explicit posture references require ground-only DRIVE, no jump/recovery')
        if (min(self._lengths.min(), self._target_lengths.min()) < state.lqr6.heights[0]-1e-12
                or max(self._lengths.max(), self._target_lengths.max()) > state.lqr6.heights[-1]+1e-12
                or abs(state.L_cur-self._lengths.mean()) > 1e-9):
            raise ValueError('Posture reference needs matching state initialization and nominal design nodes')

    def advance(self, dt):
        if not math.isfinite(dt) or not 0 < dt <= .02:
            raise ValueError('Finite ground controller timestep required')
        self._lengths += np.clip(self._target_lengths-self._lengths, -.025*dt, .025*dt)
        rate = math.radians(5.)*dt
        self._roll += float(np.clip(self._target_roll-self._roll, -rate, rate))


class TerrainFollowingReference(GroundPostureReference):
    """Rate-limited wheel-height tracking for continuous rolling on short undulations."""
    maximum_radial_rate_m_s = .45
    def __init__(self):
        super().__init__()
        self._rates = np.zeros(2)

    def advance(self, dt):
        previous = self._lengths.copy()
        super().advance(dt)
        # Preserve the base roll ramp. Use a 60 ms leg response to the moving support.
        error = self._target_lengths-previous
        self._rates = np.clip(error/.06, -self.maximum_radial_rate_m_s, self.maximum_radial_rate_m_s)
        self._lengths = previous + dt*self._rates

    def velocity_reference(self):
        return self._rates.copy(), 0.
