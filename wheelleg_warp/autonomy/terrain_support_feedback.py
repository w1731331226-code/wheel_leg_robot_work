"""Apply observed local planes to public wheel clearance without changing world pose."""
import mujoco
import numpy as np
from wheelleg_warp.autonomy.sensor_jump_control import ContactConfidence


def wheel_feedback(observer,estimate,support):
    centres,speeds,_,_,_=observer.wheel_state(estimate,estimate['position_world'],estimate['velocity_world'])
    local=dict(estimate,wheel_clearance_global=estimate['wheel_clearance'].copy(),wheel_center_vz_global=estimate['wheel_center_vz'].copy(),
        wheel_clearance=estimate['wheel_clearance'].copy(),wheel_center_vz=estimate['wheel_center_vz'].copy(),support_reference_valid=support['valid'].copy(),support_reference=support)
    model=observer.model;data=observer.geometry.data
    for side in np.flatnonzero(support['valid']):
        normal=support['normal'][side];geom=observer.wheels[side];rotation=data.geom_xmat[geom].reshape(3,3)
        if model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent=np.linalg.norm(model.geom_size[geom]*(rotation.T@normal))
        else:
            mesh=model.geom_dataid[geom];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
            extent=-float(np.min(model.mesh_vert[start:start+count]@(rotation.T@normal)))
        offset=support['plane'][side,2]*normal[2]
        local['wheel_clearance'][side]=(normal@centres[side]-offset-extent)/normal[2]
        local['wheel_center_vz'][side]=float(normal@speeds[side]/normal[2])
    return local


class SurfaceContactConfidence(ContactConfidence):
    def update(self,estimate,normal_force=None):
        result=super().update(estimate,normal_force)
        # A negative clearance beyond a whole tyre radius is an inconsistent pose
        # or surface association. It cannot be evidence of loaded tread.
        unknown=~estimate['support_reference_valid'] | (estimate['wheel_clearance'] < -.05)
        self.contact[unknown]=False;self.acquire[unknown]=0.;self.release[unknown]=0.
        result['contact']=self.contact.copy();result['near_reference'][unknown]=False;result['unload_evidence'][unknown]=True
        if unknown.any():
            self.reliable_duration=0.;result['stable_support_duration_s']=0.;result['support_recovery_candidate']=False
        result['support_reference_valid']=~unknown
        return result
