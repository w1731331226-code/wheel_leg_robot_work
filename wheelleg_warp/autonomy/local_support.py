"""Per-wheel visible planar support in a declared static scene.

Missing cells remain unknown. Interpolation spans at most the existing12cm
local-plane scale; it is labelled separately from a nearby direct return.
"""
import numpy as np
from scipy.spatial import Delaunay,QhullError
from wheelleg_warp.autonomy import terrain_map as tm

CELL=.025
MEMORY_S=30.
RADIUS=.15
MAX_EDGE=.12


class LocalSupportMap(tm.LocalHeightMap):
    def __init__(self):
        super().__init__();self.cells={};self.cache={}

    def add_scan(self,packet,sensor_pose):
        accepted=super().add_scan(packet,sensor_pose)
        if not accepted:return False
        stamp,points=self.frames[-1]
        points=points[points[:,2]<sensor_pose[2,3]-.005]
        if len(points):
            indices=np.floor(points[:,:2]/CELL).astype(int)
            order=np.lexsort((points[:,2],indices[:,1],indices[:,0]));indices=indices[order];points=points[order]
            last=np.r_[np.any(indices[1:]!=indices[:-1],axis=1),True]
            for ij,p in zip(indices[last],points[last]):self.cells[tuple(ij)]=(stamp,p.copy())
        self.cache.clear()
        return True

    def query(self,wheel_bottom_world,time_s,*,fit=True):
        points=np.asarray(wheel_bottom_world,dtype=float);now=float(time_s)
        if points.shape!=(2,3) or not np.isfinite(points).all() or not np.isfinite(now) or now<self.last_scan-1e-9 or now<self.last_observation:
            raise ValueError('Two public nominal wheel-bottom positions and current time required')
        self.last_observation=now
        result=dict(valid=np.zeros(2,bool),height_m=np.full(2,np.nan),plane=np.full((2,3),np.nan),
            normal=np.full((2,3),np.nan),age_s=np.full(2,np.inf),direct_return=np.zeros(2,bool),
            domain='Static visible piecewise-planar surfaces;bounded interpolation,not contact-force measurement')
        if not fit:return result
        for side,point in enumerate(points):
            ij=tuple(np.floor(point[:2]/CELL).astype(int));key=(ij,int(now/MEMORY_S))
            if key not in self.cache:self.cache[key]=self._patch(ij,now)
            for plane,cloud,stamps,triangles in self.cache[key]:
                simplex=int(triangles.find_simplex(point[:2]))
                if simplex<0:continue
                vertices=triangles.simplices[simplex];xy=cloud[vertices,:2]
                if now-float(np.min(stamps))>MEMORY_S:continue
                if max(np.linalg.norm(xy[a]-xy[b]) for a,b in ((0,1),(1,2),(2,0)))>MAX_EDGE:continue
                height=float(np.r_[point[:2],1.]@plane)
                if height>point[2]+.01:continue
                if result['valid'][side] and height<=result['height_m'][side]:continue
                normal=np.r_[-plane[:2],1.];normal/=np.linalg.norm(normal)
                result['valid'][side]=True;result['height_m'][side]=height;result['plane'][side]=plane;result['normal'][side]=normal
                result['age_s'][side]=now-float(np.min(stamps[vertices]))
                result['direct_return'][side]=np.min(np.linalg.norm(cloud[:,:2]-point[:2],axis=1))<=.02
        return result

    def _patch(self,index,now):
        reach=int(np.ceil(RADIUS/CELL));points=[];stamps=[]
        for i in range(index[0]-reach,index[0]+reach+1):
            for j in range(index[1]-reach,index[1]+reach+1):
                item=self.cells.get((i,j))
                if item is not None and now-item[0]<=MEMORY_S:
                    stamps.append(item[0]);points.append(item[1])
        if len(points)<8:return []
        return fit_support_planes(np.asarray(points),np.asarray(stamps))


def fit_support_planes(points,stamps):
    surfaces=[];rng=np.random.default_rng(0)
    for _ in range(2):
        if len(points)<8:break
        triples=rng.integers(0,len(points),(48,3));design=np.c_[points[:,:2],np.ones(len(points))]
        matrix=design[triples];valid=abs(np.linalg.det(matrix))>1e-6
        if not valid.any():break
        planes=np.linalg.solve(matrix[valid],points[triples[valid],2,None])[...,0]
        planes=planes[np.linalg.norm(planes[:,:2],axis=1)<=1.]
        if not len(planes):break
        error=abs(design@planes.T-points[:,2,None]);inliers=error<=.003;selected=inliers[:,np.argmax(inliers.sum(0))]
        if selected.sum()<8:break
        cloud=points[selected];plane=np.linalg.lstsq(design[selected],cloud[:,2],rcond=None)[0]
        if np.min(np.ptp(cloud[:,:2],axis=0))>=.05 and np.sqrt(np.mean((design[selected]@plane-cloud[:,2])**2))<=.002:
            try:triangles=Delaunay(cloud[:,:2])
            except QhullError:triangles=None
            if triangles is not None:surfaces.append((plane,cloud,stamps[selected],triangles))
        points=points[~selected];stamps=stamps[~selected]
    return surfaces
