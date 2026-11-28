"""Causal per-wheel support offsets for the existing inertial/range observer.

Offsets are supplied by public terrain/kinematic estimates after feedback and
used on the next packet. World pose and raw global wheel clearance remain global.
"""
import ast,inspect,textwrap
import numpy as np
from wheelleg_warp.autonomy.inertial_bridge import InertialBridge
from wheelleg_warp.autonomy.model_wheel_height import ModelWheelHeight


def support_update():
    tree=ast.parse(textwrap.dedent(inspect.getsource(InertialBridge.update)));counts=[0,0]
    class References(ast.NodeTransformer):
        def visit_Assign(self,node):
            self.generic_visit(node)
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Tuple):
                names=[n.id if isinstance(n,ast.Name) else None for n in node.targets[0].elts]
                if names==['centres','_','heights','rolling','extent']:
                    counts[0]+=1;return [node,ast.parse('heights = heights + self.support_offsets').body[0]]
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='clear':
                counts[1]+=1;node.value=ast.parse('centres[:,2]-extent-self.support_offsets',mode='eval').body
            return node
    tree=References().visit(tree)
    if counts!=[1,1]:raise RuntimeError('Expected one support prediction and one support clearance gate')
    namespace=InertialBridge.update.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),__file__+':local_support','exec'),namespace)
    return namespace['update']


class SupportReferencedInertial(InertialBridge):
    def __init__(self):
        super().__init__();self.support_offsets=np.zeros(2);self.support_observed=np.zeros(2,bool);self.support_reference_time=None

    update=support_update()


class SupportReferencedWheelHeight(ModelWheelHeight,SupportReferencedInertial):
    def set_support_reference(self,offsets_m,observed,time_s):
        offsets=np.asarray(offsets_m,dtype=float);valid=np.asarray(observed);stamp=float(time_s)
        if (offsets.shape!=(2,) or valid.shape!=(2,) or valid.dtype!=np.bool_ or not np.isfinite(offsets).all()
            or not np.isfinite(stamp) or self.previous_time is None or abs(stamp-self.previous_time)>1e-8):
            raise ValueError('Two finite causal support offsets, observed mask and current completed sensor time required')
        self.support_offsets=np.where(valid,offsets,0.);self.support_observed=valid.copy();self.support_reference_time=stamp

    def update(self,packet,lidar_packet=None):
        used=self.support_offsets.copy();mask=self.support_observed.copy();stamp=self.support_reference_time
        result=super().update(packet,lidar_packet)
        result.update(support_offsets_used_m=used,support_offsets_observed=mask,support_reference_time_s=stamp,
            domain='Declared flat start plus causal per-wheel support offsets;range reference and world pose stay global. Not true contact sensing.')
        return result
