"""CUDA first-return rays on the official visible CAD, with native moving-robot occlusion."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import warp as wp
from wheelleg_warp.autonomy import lidar_sensor as lidar
from wheelleg_warp.autonomy.lidar_sector_stream import SectorStream, SECTORS_PER_TURN, SECTOR_SECONDS, _DIRECTIONS64


@wp.kernel
def _ranges(mesh: wp.uint64, origin: wp.vec3, dirs: wp.array(dtype=wp.vec3),
            far: float, ranges: wp.array(dtype=float)):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, origin, dirs[i], far)
    ranges[i] = wp.where(hit.result, hit.t, -1.0)


@lru_cache(maxsize=1)
def static_mesh():
    root = Path(__file__).resolve().parent
    scene = ET.parse(root/'pruned_map_preview/scene.xml')
    vertices, indices = [], []
    offset = 0
    for geom in scene.findall('worldbody/geom'):
        with (root/'mujoco_full_map_preview/assets'/(geom.attrib['mesh']+'.msh')).open('rb') as f:
            nv, nn, nt, nf = np.fromfile(f, '<i4', 4)
            vertices.append(np.fromfile(f, '<f4', 3*nv).reshape(-1,3))
            if nn or nt:
                raise ValueError('Expected official CAD triangle meshes without texture/normal indices')
            indices.append(np.fromfile(f, '<i4', 3*nf)+offset)
            offset += nv
    return wp.Mesh(points=wp.array(np.concatenate(vertices),dtype=wp.vec3,device='cuda:0'),
                   indices=wp.array(np.concatenate(indices),dtype=wp.int32,device='cuda:0'))


class CudaFieldSectors(SectorStream):
    def __init__(self, robot, translation, *, pattern):
        super().__init__(pattern=pattern)
        self.robot, self.pose = robot, mujoco.MjData(robot)
        self.translation = np.asarray(translation)
        self.mesh = static_mesh()
        self.directions = lidar.DIRECTIONS if pattern=='32x720' else _DIRECTIONS64
        self.count_per_sector = self.directions.shape[0]*self.directions.shape[1]//SECTORS_PER_TURN
        self.range_buffer = wp.empty(self.count_per_sector,dtype=float,device='cuda:0')
        self.rays = wp.empty(self.count_per_sector,dtype=wp.vec3,device='cuda:0')

    def capture(self, model, data):
        if data.time+1e-9 < self.next_time:
            return None
        if data.time-self.next_time > SECTOR_SECONDS+1e-9:
            raise ValueError('Missed physical LiDAR sector')
        sector = self.count%SECTORS_PER_TURN
        width = self.directions.shape[1]//SECTORS_PER_TURN
        directions = self.directions[:,sector*width:(sector+1)*width]
        site=model.site(lidar.SITE).id
        origin=data.site_xpos[site]
        world=np.ascontiguousarray(directions.reshape(-1,3)@data.site_xmat[site].reshape(3,3).T)
        self.rays.assign(world.astype(np.float32))
        wp.launch(_ranges,len(world),inputs=[self.mesh.id,wp.vec3(*(origin-self.translation)),self.rays,lidar.FAR,self.range_buffer],device='cuda:0')
        self.pose.qpos[:]=data.qpos
        mujoco.mj_kinematics(self.robot,self.pose)
        mujoco.mj_comPos(self.robot,self.pose)
        body_geom=np.empty(len(world),np.int32)
        body_dist=np.empty(len(world))
        mujoco.mj_multiRay(self.robot,self.pose,origin,world.ravel(),None,False,-1,
                           body_geom,body_dist,None,len(world),lidar.FAR)
        ranges=self.range_buffer.numpy()
        valid=(ranges>=lidar.NEAR)&(ranges<=lidar.FAR)&((body_geom<0)|(body_dist>ranges))
        ranges[~valid]=np.nan
        ranges=ranges.reshape(directions.shape[:2])
        self.count+=1
        self.next_time=self.count*SECTOR_SECONDS
        return dict(time_s=np.array(data.time),ranges_m=ranges,valid=valid.reshape(ranges.shape),
                    points_sensor_m=(directions*ranges[...,None]).astype(np.float32))
