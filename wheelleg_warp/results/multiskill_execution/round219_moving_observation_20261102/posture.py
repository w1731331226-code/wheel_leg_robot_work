"""Smooth existing15–30cm references; actuator and collision limits stay in the original controller."""
import numpy as np
from wheelleg_warp.autonomy.ground_posture import GroundPostureReference
from wheelleg_warp.autonomy.settled_posture_bridge import SettledPostureBridge

PEAK_LENGTH_RATE_M_S=.15


class SmoothPostureReference(GroundPostureReference):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._start_lengths=self._lengths.copy();self._transition_elapsed=0.;self._transition_duration=0.

    def set_target(self,lengths_m,roll_rad=0.):
        super().set_target(lengths_m,roll_rad)
        self._start_lengths=self._lengths.copy();self._transition_elapsed=0.
        self._transition_duration=1.875*float(abs(self._target_lengths-self._start_lengths).max())/PEAK_LENGTH_RATE_M_S

    def advance(self,dt):
        super().advance(dt)
        if self._transition_duration==0.:return
        self._transition_elapsed=min(self._transition_duration,self._transition_elapsed+dt)
        u=self._transition_elapsed/self._transition_duration
        fraction=u**3*(10.+u*(-15.+6.*u))
        self._lengths=self._start_lengths+(self._target_lengths-self._start_lengths)*fraction


class SmoothPostureBridge(SettledPostureBridge):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._reference=SmoothPostureReference()
