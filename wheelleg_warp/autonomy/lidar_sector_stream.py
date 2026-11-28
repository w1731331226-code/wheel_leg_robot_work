"""Causal 10 Hz full-turn LiDAR, delivered as 200 Hz consecutive 18-degree sectors.

Default32x36 or explicit64x18 rays per sector share the old32x720x10 budget.
Each5ms sector is instantaneous; intra-sector motion and noise are
still omitted. No points from unacquired sectors are returned.
"""
import mujoco
import numpy as np
from wheelleg_warp.autonomy import lidar_sensor as lidar

SECTORS_PER_TURN=20
SECTOR_SECONDS=.005
_az64,_el64=np.meshgrid(np.linspace(-np.pi,np.pi,360,endpoint=False),np.deg2rad(np.linspace(-60.,30.,64)))
_DIRECTIONS64=np.stack([np.cos(_el64)*np.cos(_az64),np.cos(_el64)*np.sin(_az64),np.sin(_el64)],axis=-1)


def scan_sector(model,data,sector_index,*,pattern='32x720'):
    if not isinstance(sector_index,(int,np.integer)) or not 0<=sector_index<SECTORS_PER_TURN:
        raise ValueError('Sector index0..19 required')
    if pattern not in ('32x720','64x360'):raise ValueError('Declared equal-budget scan pattern required')
    full=lidar.DIRECTIONS if pattern=='32x720' else _DIRECTIONS64
    width=full.shape[1]//SECTORS_PER_TURN
    columns=np.arange(sector_index*width,(sector_index+1)*width)
    directions=full[:,columns]
    site=model.site(lidar.SITE).id;rotation=data.site_xmat[site].reshape(3,3)
    world=np.ascontiguousarray(directions.reshape(-1,3)@rotation.T)
    geoms=np.full(len(world),-1,dtype=np.int32);distance=np.full(len(world),-1.,dtype=np.float64)
    mujoco.mj_multiRay(model,data,data.site_xpos[site],world.ravel(),None,True,-1,geoms,distance,None,len(world),lidar.FAR)
    chassis=model.body('chassis').id;robot=np.zeros(model.nbody,dtype=bool)
    for body in range(1,model.nbody):robot[body]=body==chassis or robot[model.body_parentid[body]]
    hit=geoms>=0;own=np.zeros(len(world),dtype=bool);own[hit]=robot[model.geom_bodyid[geoms[hit]]]
    valid=hit&~own&np.isfinite(distance)&(distance>=lidar.NEAR)&(distance<=lidar.FAR)
    distance[~valid]=np.nan
    ranges=distance.astype(np.float32).reshape(full.shape[0],width)
    return dict(ranges_m=ranges,valid=valid.reshape(ranges.shape),points_sensor_m=(directions*ranges[...,None]).astype(np.float32),
        time_s=np.array(data.time,dtype=np.float64))


class SectorStream:
    def __init__(self,*,pattern='32x720'):
        if pattern not in ('32x720','64x360'):raise ValueError('Declared equal-budget scan pattern required')
        self.count=0;self.next_time=0.;self._pattern=pattern

    @property
    def pattern(self):return self._pattern

    def capture(self,model,data):
        if float(data.time)+1e-9<self.next_time:return None
        if float(data.time)-self.next_time>SECTOR_SECONDS+1e-9:
            raise ValueError('Missed sector clock; do not manufacture historical measurements')
        packet=scan_sector(model,data,self.count%SECTORS_PER_TURN,pattern=self.pattern)
        self.count+=1;self.next_time=self.count*SECTOR_SECONDS
        return packet
