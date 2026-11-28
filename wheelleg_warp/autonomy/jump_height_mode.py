"""Obstacle-plus-clearance and manual fixed-height selection from measured classic profiles."""
from dataclasses import dataclass,replace
import math
from typing import Literal


@dataclass(frozen=True)
class HeightRequest:
    mode:Literal['obstacle_clearance','fixed']='obstacle_clearance'
    clearance_margin_m:float=.02
    fixed_height_m:float=.10


@dataclass(frozen=True)
class HeightSample:
    name:str
    measured_clearance_m:float
    com_vz_limit_m_s:float
    momentum_roll_rate_rad_s:float|None=None


@dataclass(frozen=True)
class HeightSelection:
    mode:str
    requested_clearance_m:float
    selected_nominal_clearance_m:float
    com_vz_limit_m_s:float
    sample_name:str
    momentum_roll_rate_rad_s:float|None=None


class HeightCalibration:
    def __init__(self,samples,*,force_scale=.24,approach_speed_m_s=1.,preparation_distance_m=2.2):
        samples=tuple(sorted(samples,key=lambda s:s.measured_clearance_m))
        if not samples or any(not math.isfinite(s.measured_clearance_m) or s.measured_clearance_m<=0 or not math.isfinite(s.com_vz_limit_m_s) or s.com_vz_limit_m_s<=0 for s in samples):
            raise ValueError('Positive finite measured clearance/velocity samples required')
        self.samples=samples;self.force_scale=force_scale;self.approach_speed_m_s=approach_speed_m_s;self.preparation_distance_m=preparation_distance_m

    def select(self,request:HeightRequest,*,obstacle_height_m=None):
        if request.mode=='obstacle_clearance':
            if obstacle_height_m is None or not math.isfinite(obstacle_height_m) or obstacle_height_m<0 or not math.isfinite(request.clearance_margin_m) or request.clearance_margin_m<0:
                raise ValueError('Observed obstacle height above takeoff support and nonnegative clearance margin required')
            target=float(obstacle_height_m+request.clearance_margin_m)
        elif request.mode=='fixed':
            if not math.isfinite(request.fixed_height_m) or request.fixed_height_m<=0:raise ValueError('Positive finite manual fixed clearance required')
            target=float(request.fixed_height_m)
        else:raise ValueError('Height mode must be obstacle_clearance or fixed')
        available=[s for s in self.samples if s.measured_clearance_m>=target]
        if not available:raise ValueError('Requested clearance exceeds the measured profile library')
        selected=available[0]
        return HeightSelection(request.mode,target,selected.measured_clearance_m,selected.com_vz_limit_m_s,selected.name,selected.momentum_roll_rate_rad_s)

    def configure(self,executor,request:HeightRequest,*,commit_x_m,obstacle_height_m=None):
        selection=self.select(request,obstacle_height_m=obstacle_height_m)
        parameters=replace(executor.parameters,commit_x_m=float(commit_x_m),com_vz_limit_m_s=selection.com_vz_limit_m_s,
            force_scale=self.force_scale,approach_speed_m_s=self.approach_speed_m_s,preparation_distance_m=self.preparation_distance_m,
            momentum_roll_rate_rad_s=selection.momentum_roll_rate_rad_s)
        executor.configure(parameters)
        return selection
