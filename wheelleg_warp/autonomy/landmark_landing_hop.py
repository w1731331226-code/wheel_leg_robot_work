"""Anchor-consistent approach and an observed landing region checked before commitment."""
import numpy as np
from wheelleg_warp.autonomy.prepared_heading_hop import PreparedHeadingHop
from wheelleg_warp.autonomy.spatial_hop import SpatialHopExecutor
from wheelleg_warp.autonomy.front_landmark import FrontLandmarkAlignment
from wheelleg_warp.autonomy.terrain_support_feedback import wheel_feedback
from wheelleg_warp.autonomy.active_landing_plan import footprint_support


class LandmarkLandingHop(PreparedHeadingHop):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.front_alignment=FrontLandmarkAlignment();self.active_plan=None
        self.landmark_shift_xy=np.zeros(2);self.pose_correction_events=[];self.landing_revalidation_events=[]
        self.next_landing_check=0.;self.last_landing_validation=None;self.current_landing_points=None;self.landing_region_valid=False

    def request_jump(self,state,profile,stamp):
        event=super().request_jump(state,profile,stamp)
        if event['accepted'] and self.active_plan is not None:
            self.front_alignment.set_anchor(self.active_plan['geometry']);self.next_landing_check=stamp
            self.last_landing_validation=None;self.landing_region_valid=False
        return event

    def evaluate(self,model,e,state):
        self.landmark_shift_xy[:]=0.
        approaching=self.mode=='JUMP' and not self.triggered and self.active_plan is not None
        if approaching:
            match=self.front_alignment.update(self.scan_packet,e)
            if match['applied']:
                shift=np.asarray(match['shift_xy_m']);self.observer.position[:2]+=shift
                e=dict(e,position_world=self.observer.position.copy(),pose_world=e['pose_world'].copy());e['pose_world'][:2,3]+=shift
                self.landmark_shift_xy=shift;self.pose_correction_events.append(match)
        if self.scan_packet is not None:
            pose=e['pose_world'].copy();pose[:3,3]+=pose[:3,:3]@self.terrain_geometry.mount
            self.support_map.add_scan(self.scan_packet,pose);self.terrain_geometry.add_scan(self.scan_packet,pose)
        centres,_,_,_,extent=self.observer.wheel_state(e,e['position_world'],e['velocity_world'])
        bottom=centres.copy();bottom[:,2]-=extent;self.observed_support=self.support_map.query(bottom,e['time_s'])
        if approaching and float(e['position_world'][0])>=self.commit_x-.8:
            at_commit=float(e['position_world'][0])>=self.commit_x
            if e['time_s']+1e-9>=self.next_landing_check or at_commit:self._revalidate_landing(e)
            if at_commit and not self.landing_region_valid:
                self.failure='landing_region_unobserved_at_commit';raise RuntimeError(self.failure)
        current=self._contact_reference(self.observed_support);self.contact_reference=wheel_feedback(self.observer,e,current)
        landing=self.landing_target if self.mode=='JUMP' and self.landing_target is not None else current
        if self.mode=='JUMP' and self.landing_target is None:landing=self._horizontal_reference(self.observed_support)
        local=wheel_feedback(self.observer,e,landing);local['contact_support_estimate']=self.contact_reference;self.landing_reference=local
        return SpatialHopExecutor.evaluate(self,model,local,state)

    def _revalidate_landing(self,e):
        geometry=self.active_plan['geometry'];forward=np.asarray(geometry['approach_direction_world'])[:2]
        points,lateral,remaining=project_landing_region(self.active_plan,e)
        frame,coverage=footprint_support(self.support_map,points,np.r_[forward,0.],e['time_s'])
        self.next_landing_check=float(e['time_s'])+.1;self.landing_region_valid=coverage['complete']
        record=dict(time_s=float(e['time_s']),lateral_shift_m=lateral,remaining_to_commit_s=remaining,points_world_m=points.tolist(),
            coverage=coverage,accepted=coverage['complete'],source='Currentpublic pose/velocity andsamecalibrated flightprimitive;no futureactualfoot positions')
        if coverage['complete']:
            self.set_landing_support(frame);self.last_landing_validation=record;self.current_landing_points=points
            record['landing_support']={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in frame.items()}
        self.landing_revalidation_events.append(record)


def project_landing_region(plan,e):
    best=plan['chosen_plan']['best'];forward=np.asarray(plan['geometry']['approach_direction_world'])[:2];left=np.array([-forward[1],forward[0]])
    commit=np.asarray(best['commit_world_xy_m']);position=e['position_world'][:2];velocity=e['velocity_world'][:2]
    remaining=max(0.,float((commit-position)@forward))/max(.5,float(velocity@forward))
    lateral=float((position-commit)@left+remaining*(velocity@left))
    points=np.asarray(best['nominal_landing_bottom_world_m']).copy();points[:,:2]+=lateral*left
    return points,lateral,remaining
