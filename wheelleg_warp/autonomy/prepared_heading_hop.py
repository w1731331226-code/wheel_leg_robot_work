"""Classic PREP heading stiffness matched to the existing heading-readiness gate."""
import ast,inspect
import wheelleg_sim as sim
from wheelleg_warp.autonomy.spatial_hop import contact_qualified_control
from wheelleg_warp.autonomy.terrain_hop import TerrainHopExecutor


def prepared_heading_control(scale,gain):
    previous=contact_qualified_control(scale);tree=ast.parse(inspect.getsource(sim.control))
    old_yaw=ast.parse('-0.4 * yaw_error',mode='eval').body
    yaw=[n for n in ast.walk(tree) if ast.dump(n)==ast.dump(old_yaw)]
    old_land=ast.parse('st.jp_was_air and not airborne and jp_el > 0.05',mode='eval').body
    land=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.dump(n.test)==ast.dump(old_land)]
    if len(yaw)!=1 or len(land)!=1:raise RuntimeError('Expected one classic heading term and one FLY-to-LAND predicate')
    yaw[0].left=ast.copy_location(ast.parse(f'-({float(gain)!r} if st.jp_pending else 0.4)',mode='eval').body,yaw[0].left)
    land[0].test.values[1]=ast.copy_location(ast.Name(id='contact',ctx=ast.Load()),land[0].test.values[1])
    namespace=previous.__globals__.copy();exec(compile(ast.fix_missing_locations(tree),sim.__file__+':prepared_heading','exec'),namespace)
    return namespace['control']


class PreparedHeadingHop(TerrainHopExecutor):
    def configure(self,parameters):
        super().configure(parameters)
        self._classic=prepared_heading_control(parameters.force_scale,2.)
