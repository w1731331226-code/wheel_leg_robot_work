"""Public-packet wheel geometry for a fixed nominal ellipsoid/mesh model.

Extracted from the old ModelWheelHeight geometry, without its motor residual
interface. This retains the known-horizontal-reference observer limitation.
"""
import mujoco
import numpy as np
from wheelleg_warp.autonomy import lidar_inertial_height,world


class ModelWheelHeight(lidar_inertial_height.LidarInertialHeight):
    def __init__(self, nominal_model):
        if nominal_model.nu != 6:
            raise ValueError('A six-motor nominal wheel-leg model is required')
        super().__init__(mount_position=world.LIDAR_MOUNT,range_velocity_update=False,temporal_normal=True)
        from wheelleg_warp.autonomy.sensor_jump_control import NominalJumpGeometry
        self.model=nominal_model;self.geometry=NominalJumpGeometry(nominal_model)
        self.wheels=[nominal_model.geom('wheel_collide_'+s).id for s in ('L','R')]
        allowed={int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),int(mujoco.mjtGeom.mjGEOM_MESH)}
        if any(int(nominal_model.geom_type[g]) not in allowed for g in self.wheels):
            raise ValueError('Only declared ellipsoid or mesh wheel models supported')
        self.cache_key=self.cache=None
        # shortcut: Nominal geometry is fixed; rebuild the observer after model changes.

    def wheel_state(self, values, position, velocity):
        shapes=dict(gyro=(3,),joint_position=(2,2),joint_velocity=(2,2),wheel_angle=(2,),wheel_speed=(2,))
        public={k:np.asarray(values[k],dtype=float) for k in shapes}
        position,velocity=np.asarray(position,dtype=float),np.asarray(velocity,dtype=float)
        if (any(public[k].shape!=shape or not np.isfinite(public[k]).all() for k,shape in shapes.items())
            or position.shape!=(3,) or velocity.shape!=(3,) or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
            raise ValueError('Finite public gyro/active encoders and estimated position/velocity required')
        rotation=self.rotation.as_matrix()
        key=(rotation.tobytes(),*(public[k].tobytes() for k in shapes))
        if key!=self.cache_key:
            estimate=dict(public,position_world=np.zeros(3),velocity_world=np.zeros(3),
                quaternion_wxyz=self.rotation.as_quat()[[3,0,1,2]],pose_world=np.eye(4))
            estimate['pose_world'][:3,:3]=rotation
            self.geometry.centre_of_mass(estimate);self.geometry.relative_motion(estimate)
            data=self.geometry.data;data.qvel[3:6]=public['gyro']
            offsets=[];relative_velocity=[];extents=[];rolling=[]
            for geom in self.wheels:
                orientation=data.geom_xmat[geom].reshape(3,3)
                if self.model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    size=self.model.geom_size[geom]
                    local=-(size**2)*orientation[2]/np.linalg.norm(size*orientation[2])
                else:
                    mesh=self.model.geom_dataid[geom];start=self.model.mesh_vertadr[mesh];count=self.model.mesh_vertnum[mesh]
                    vertices=self.model.mesh_vert[start:start+count];z=vertices@orientation[2]
                    local=vertices[z<=z.min()+1e-7].mean(axis=0)
                contact_offset=orientation@local;extent=-float(contact_offset[2])
                jp=np.zeros((3,self.model.nv));jr=np.zeros_like(jp)
                mujoco.mj_jacGeom(self.model,data,jp,jr,geom)
                relative=jp@data.qvel;omega=jr@data.qvel
                offsets.append(data.geom_xpos[geom].copy());relative_velocity.append(relative)
                extents.append(extent);rolling.append(-relative-np.cross(omega,contact_offset))
            self.cache=tuple(np.asarray(x) for x in (offsets,relative_velocity,extents,rolling));self.cache_key=key
        offsets,relative,extents,rolling=self.cache
        return position+offsets,velocity+relative,extents-offsets[:,2],rolling.copy(),extents.copy()
