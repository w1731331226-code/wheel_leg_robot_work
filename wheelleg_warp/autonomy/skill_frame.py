"""Planar progress coordinates from a public observed approach direction."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SkillFrame:
    origin_xy:np.ndarray
    forward_xy:np.ndarray

    def __post_init__(self):
        origin=np.asarray(self.origin_xy,dtype=float);forward=np.asarray(self.forward_xy,dtype=float)
        if origin.shape!=(2,) or forward.shape!=(2,) or not np.isfinite(np.r_[origin,forward]).all() or np.linalg.norm(forward)<1e-9:
            raise ValueError('Finite planar origin andnonzero observed approach direction required')
        object.__setattr__(self,'origin_xy',origin.copy())
        object.__setattr__(self,'forward_xy',forward/np.linalg.norm(forward))

    def progress(self,position):return float((np.asarray(position)[:2]-self.origin_xy)@self.forward_xy)
    def speed(self,velocity):return float(np.asarray(velocity)[:2]@self.forward_xy)
    def point(self,progress):return self.origin_xy+float(progress)*self.forward_xy


class FramePlanner:
    def __init__(self,planner,owner):
        self.planner=planner;self.owner=owner;self.metadata=planner.metadata

    def plan(self,geometry,**kwargs):
        result=self.planner.plan(geometry,**kwargs);frame=self.owner.skill_frame
        candidates=[dict(c,commit_x_m=frame.progress(c['commit_world_xy_m'])) if 'commit_world_xy_m' in c else c for c in result.get('candidates', [])]
        best=result.get('best')
        if best is not None:best=dict(best,commit_x_m=frame.progress(best['commit_world_xy_m']))
        return dict(result,candidates=candidates,best=best,
            parameter_frame=dict(origin_xy_m=frame.origin_xy.tolist(),forward_xy=frame.forward_xy.tolist(),
                                 legacy_commit_x_field_means='progress_along_observed_skill_frame'))


def waypoint_observation(points,valid,estimate,time_s):
    """Encode the caller's checked current/next body-route command, not support permission."""
    heading=estimate['pose_world'][:2,0];heading=heading/np.linalg.norm(heading)
    axes=np.column_stack((heading,[-heading[1],heading[0]]))
    return dict(time_s=float(time_s),waypoints_world_xy_m=points.copy(),
        waypoints_body_heading_xy_m=(points-estimate['position_world'][:2])@axes,
        valid=valid.copy(),public_pose=estimate['pose_world'].copy(),terrain_permission=False,
        target_semantics='Commanded current/next body route points;not future terrain orsupport permission')
