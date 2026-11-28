"""World lower surface for the wheel shapes used by the development worlds."""
import mujoco
import numpy as np


def lower_height(model, data, geom):
    kind = model.geom_type[geom]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(data.geom_xpos[geom, 2]-np.linalg.norm(rotation[2]*model.geom_size[geom]))
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+count]
        return float(data.geom_xpos[geom, 2]+np.min(vertices@rotation[2]))
    raise ValueError('Unsupported wheel collision shape')
