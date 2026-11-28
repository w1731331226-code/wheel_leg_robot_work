"""Serialize the actual numerical classic design consumed by task resets."""
from pathlib import Path
import numpy as np


def save_design(path,design):
    heights,table,mass_scale,timestep=design
    np.savez_compressed(Path(path),heights=np.asarray(heights),gains=np.stack([r[0] for r in table]),
        feed=np.stack([r[1] for r in table]),theta=np.array([r[2] for r in table]),
        mass_scale=np.array(mass_scale),timestep=np.array(timestep))


def load_design(path):
    with np.load(path,allow_pickle=False) as a:
        h=a['heights'].copy();g=a['gains'].copy();f=a['feed'].copy();theta=a['theta'].copy()
        mass=float(a['mass_scale']);dt=float(a['timestep'])
    if (h.ndim!=1 or len(h)<2 or g.shape!=(len(h),2,6) or f.shape!=(len(h),3) or theta.shape!=(len(h),)
            or not all(np.isfinite(x).all() for x in (h,g,f,theta)) or np.any(np.diff(h)<=0)
            or not np.isfinite(mass) or mass<=0 or not np.isfinite(dt) or dt<=0):
        raise ValueError('Invalid numerical initialization design')
    for x in (h,g,f,theta):x.setflags(write=False)
    return h,tuple((g[i],f[i],float(theta[i])) for i in range(len(h))),mass,dt
