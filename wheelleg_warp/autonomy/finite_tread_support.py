"""Vertical separation of the encoder-reconstructed tread from bounded official CAD faces."""
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


class FiniteTreadSupport:
    source = Path(__file__).with_name('finite_tread_gap.cpp')

    def __init__(self, observer):
        model = observer.model
        meshes = model.geom_dataid[observer.wheels]
        mesh = meshes[0]
        start = model.mesh_vertadr[mesh]
        self.vertices = np.ascontiguousarray(model.mesh_vert[start:start+model.mesh_vertnum[mesh]], dtype=np.float64)
        start = model.mesh_faceadr[mesh]
        self.faces = np.ascontiguousarray(model.mesh_face[start:start+model.mesh_facenum[mesh]], dtype=np.int32)
        self.radius = np.linalg.norm(self.vertices, axis=1).max()
        terrain = observer.global_map
        self.root = Path(terrain.prior_path).parent
        self.shift = terrain.world_translation
        removed = set(json.loads((self.root/'pruned_details.json').read_text())['removed_part_ids'])
        self.parts = [part for part in json.loads((self.root/'collision_classification.json').read_text())['parts']
                      if part['index'] not in removed]
        self.bounds = np.array([part['bounds_m'] for part in self.parts]) + self.shift
        self.low = self.high = None
        with TemporaryDirectory() as tmp:
            lib = Path(tmp)/'tread.so'
            subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(self.source),'-o',str(lib)],check=True)
            self.kernel = ctypes.CDLL(str(lib)).replay_gaps
        self.kernel.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*7
        self.kernel.restype = None

    def query(self, centres, rotations):
        low, high = centres.min(0)-self.radius, centres.max(0)+self.radius
        if self.low is None or (low<self.low).any() or (high>self.high).any():
            self.low, self.high = low-.30, high+.30
            facets = []
            near = ((self.bounds[:,1]>=self.low)&(self.bounds[:,0]<=self.high)).all(1)
            for index in np.flatnonzero(near):
                with np.load(self.root/'full_map_meshes'/self.parts[index]['file']) as data:
                    roads = data['vertices'][data['triangles']]+self.shift
                keep = ((roads.max(1)>=self.low)&(roads.min(1)<=self.high)).all(1)
                facets.extend(roads[keep])
            self.roads = np.ascontiguousarray(facets,dtype=np.float64).reshape(-1,3,3)
        gaps, winners = np.empty(2), np.empty(2,np.int32)
        arrays = (self.vertices,self.faces,self.roads,np.ascontiguousarray(centres,dtype=np.float64),
                  np.ascontiguousarray(rotations,dtype=np.float64),gaps,winners)
        self.kernel(2,len(self.vertices),len(self.faces),len(self.roads),*(a.ctypes.data for a in arrays))
        return gaps, self.roads[winners[winners>=0]]
