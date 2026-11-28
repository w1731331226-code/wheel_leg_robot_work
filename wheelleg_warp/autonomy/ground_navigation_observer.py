"""Shared ground observer; unchanged tread-velocity geometry from the validated classic controller."""
import numpy as np,mujoco
from wheelleg_warp.autonomy.model_wheel_height import ModelWheelHeight

class GroundPatchObserver(ModelWheelHeight):
    def __init__(self,nominal):
        super().__init__(nominal)
        if any(nominal.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH for g in self.wheels):raise ValueError('Rounded mesh ground profile required')
        self.patch_key=None;self.patch_velocity=np.zeros((2,3));self.axial_lever=np.zeros(2)
    def wheel_state(self,values,position,velocity):
        centres,speeds,heights,rolling,extents=super().wheel_state(values,position,velocity)
        if self.patch_key!=self.cache_key:
            d=self.geometry.data;corrections=[];levers=[]
            for side,g in enumerate(self.wheels):
                rot=d.geom_xmat[g].reshape(3,3);mid=int(self.model.geom_dataid[g]);start=int(self.model.mesh_vertadr[mid]);n=int(self.model.mesh_vertnum[mid]);vertices=self.model.mesh_vert[start:start+n];z=vertices@rot[2];point=rot@vertices[z<=z.min()+1e-7].mean(0)
                axis=d.xaxis[self.model.joint('wheel'+str(side+1)).id].copy()
                if abs(axis[2])>np.sin(np.deg2rad(5))+1e-9:raise ValueError('Ground tread-midline hypothesis limited to5deg axle tilt')
                jr=np.zeros((3,self.model.nv));mujoco.mj_jacGeom(self.model,d,None,jr,g);omega=jr@d.qvel;lever=float(axis@point)
                # Height/extents remain geometric minima. Only the axial lever in rolling velocity changes.
                corrections.append(np.cross(omega,axis*lever));levers.append(lever)
            self.patch_velocity=np.array(corrections);self.axial_lever=np.array(levers);self.patch_key=self.cache_key
        return centres,speeds,heights,rolling+self.patch_velocity,extents


from wheelleg_warp.autonomy.support_referenced_observer import SupportReferencedWheelHeight


class GroundNavigationObserver(GroundPatchObserver, SupportReferencedWheelHeight):
    """Tread-velocity hypothesis with causal per-wheel support-height offsets."""
