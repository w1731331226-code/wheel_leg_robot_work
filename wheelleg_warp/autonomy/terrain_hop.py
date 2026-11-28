"""Observed local support augments the explicitly declared horizontal-reference jump.

The inherited horizontal reference is a contact hypothesis, never a measured
walkable map cell. Current contact and the intended landing plane are separate.
"""
from dataclasses import replace
import math
import numpy as np
from wheelleg_warp.autonomy.local_support import LocalSupportMap
from wheelleg_warp.autonomy.terrain_support_feedback import wheel_feedback,SurfaceContactConfidence
from wheelleg_warp.autonomy.sensor_jump_control import ComSupportResidual
from wheelleg_warp.autonomy.spatial_hop import SpatialHopExecutor
from wheelleg_warp.autonomy.obstacle_geometry import LidarObstacleGeometry


class CurrentSurfaceConfidence(SurfaceContactConfidence):
    def update(self,estimate,normal_force=None):
        return super().update(estimate['contact_support_estimate'],normal_force)


class CurrentSurfaceResidual(ComSupportResidual):
    def update(self,estimate,relative,relative_velocity):
        return super().update(estimate['contact_support_estimate'],relative,relative_velocity)


class TerrainHopExecutor(SpatialHopExecutor):
    def __init__(self,model,nominal,parameters,*,known_horizontal_reference_m):
        if not math.isfinite(known_horizontal_reference_m):raise ValueError('Explicit calibrated horizontal-reference height required')
        super().__init__(model,nominal,parameters)
        self.reference_z=float(known_horizontal_reference_m);self.support_map=LocalSupportMap();self.terrain_geometry=LidarObstacleGeometry()
        self.confidence=CurrentSurfaceConfidence(immediate_model_unload=True)
        self.support_residual=CurrentSurfaceResidual(nominal.body_mass.sum(),derivative_order=2)
        self.observed_support=None;self.contact_reference=None;self.landing_reference=None;self.landing_target=None
        self.landing_contact_allowed=np.zeros(2,bool)

    def configure(self,parameters):
        super().configure(parameters);self._classic=self.classic_control;self.classic_control=self._run_classic

    def set_landing_support(self,support):
        if self.mode!='GROUND' and self.triggered:raise ValueError('Landing target must be chosen before spatial commitment')
        if not support['valid'].all():raise ValueError('Both landing planes must be observed;unknown is not a landing target')
        self.landing_target={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in support.items()}

    def align_uncommitted_front(self,front_x_m,calibrated_front_to_commit_m):
        if self.mode!='GROUND' and self.triggered:raise ValueError('Cannot move a committed takeoff point')
        commit=float(front_x_m+calibrated_front_to_commit_m)
        if not math.isfinite(commit):raise ValueError('Finite measured front and calibrated offset required')
        self.parameters=replace(self.parameters,commit_x_m=commit);self.commit_x=commit;self.prepare_x=commit-self.parameters.preparation_distance_m

    def evaluate(self,model,e,state):
        if self.scan_packet is not None:
            pose=e['pose_world'].copy();pose[:3,3]+=pose[:3,:3]@self.terrain_geometry.mount
            self.support_map.add_scan(self.scan_packet,pose);self.terrain_geometry.add_scan(self.scan_packet,pose)
        centres,_,_,_,extents=self.observer.wheel_state(e,e['position_world'],e['velocity_world'])
        bottom=centres.copy();bottom[:,2]-=extents
        self.observed_support=self.support_map.query(bottom,e['time_s'])
        current=self._contact_reference(self.observed_support)
        self.contact_reference=wheel_feedback(self.observer,e,current)
        landing=self.landing_target if self.mode=='JUMP' and self.landing_target is not None else current
        if self.mode=='JUMP' and self.landing_target is None:landing=self._horizontal_reference(self.observed_support)
        local=wheel_feedback(self.observer,e,landing);local['contact_support_estimate']=self.contact_reference
        self.landing_reference=local
        return super().evaluate(model,local,state)

    def _horizontal_reference(self,observed):
        reference={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in observed.items()}
        reference['valid'][:]=True;reference['height_m'][:]=self.reference_z;reference['plane'][:]=[0.,0.,self.reference_z];reference['normal'][:]=[0.,0.,1.]
        reference['reference_assumed']=np.ones(2,bool)
        return reference

    def _contact_reference(self,observed):
        reference=self._horizontal_reference(observed);seen=observed['valid']
        for name in ('height_m','plane','normal','age_s','direct_return'):reference[name][seen]=observed[name][seen]
        reference['reference_assumed'][seen]=False
        return reference

    def _run_classic(self,model,feedback,state,residual=None):
        self.landing_contact_allowed=self.contact_estimate['contact']&(abs(self.estimate['wheel_clearance'])<=.01)
        original=feedback.contact
        if state.jp=='FLY':
            feedback.contact=tuple(c for c in original if self.landing_contact_allowed[0 if c.geom1==model.geom('wheel_collide_L').id else 1])
            feedback.ncon=len(feedback.contact)
        self._classic(model,feedback,state,residual=residual)
        feedback.contact=original;feedback.ncon=len(original)
