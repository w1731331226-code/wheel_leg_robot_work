"""Plan the first descending contact with an observed raised top, not its rear floor."""
from types import FunctionType
import ast,inspect,textwrap
import numpy as np,mujoco
from wheelleg_warp.autonomy.observed_box_plan import ObservedBoxPlanner
from wheelleg_warp.autonomy import active_landing_plan as original


def top_geometry_search():
    tree=ast.parse(textwrap.dedent(inspect.getsource(ObservedBoxPlanner.plan)));count=0
    target=ast.parse('np.any(target[:,0]<depth+.06)',mode='eval').body
    class TopRegion(ast.NodeTransformer):
        def visit_If(self,node):
            nonlocal count
            if ast.dump(node.test)==ast.dump(target):
                count+=1;node.test=ast.parse('np.any(target[:,0]<.06) or np.any(target[:,0]>depth-.06)',mode='eval').body
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if node.value=='nominal_landing_not_beyond_box':node.value='nominal_landing_outside_top_interior'
            return node
    tree=TopRegion().visit(tree)
    if count!=1:raise RuntimeError('Expected one original rear-floor landing condition')
    namespace=ObservedBoxPlanner.plan.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),__file__+':top_geometry','exec'),namespace)
    return namespace['plan']


class TopLandingPlanner(ObservedBoxPlanner):
    _search=top_geometry_search()

    def __init__(self,path):
        super().__init__(path);self.full_qpos=self.qpos;self.full_centres=self.centres
        nominal=self.spec.compile();data=mujoco.MjData(nominal);self.bottoms=[]
        wheels=[nominal.geom('wheel_collide_'+side).id for side in ('L','R')]
        from wheelleg_warp.autonomy.wheel_geometry import lower_height
        for q in self.full_qpos:
            data.qpos[:]=q;mujoco.mj_kinematics(nominal,data)
            points=data.geom_xpos[wheels].copy();points[:,2]=[lower_height(nominal,data,g) for g in wheels];self.bottoms.append(points)
        self.bottoms=np.asarray(self.bottoms)

    def plan(self,geometry,**kwargs):
        mapped = geometry.get('status')=='known_map_front' and geometry.get('source')=='official_CAD_prior'
        if geometry['status']!='measured_front' and not mapped:return dict(feasible=False,status='unknown_front_geometry')
        height=float(geometry['height']['height_m']);level=height+kwargs.get('fit_margin_m',.002)
        common=self.bottoms[:,:,2].min(1);apex=int(np.argmax(common));descending=np.flatnonzero((np.arange(len(common))>apex)&(common<=level))
        if common[apex]<=level or not len(descending):return dict(feasible=False,status='no_descending_top_intersection')
        last=int(descending[0])-1
        self.qpos=self.full_qpos[:last+1];self.centres=self.full_centres[:last+1];self.landing=self.bottoms[last].copy();self.landing[:,2]=height
        result=self._search(geometry,**kwargs)
        result.update(landing_kind='observed_top',last_free_flight_template_row=last,nominal_contact_height_m=height,
            terminal_geometry_level_m=level,original_template_rows=len(self.full_qpos),checked_template_rows=last+1,
            postcontact_flat_flight_not_used=True,contact_handoff_requires_actual_validation=True)
        return result


def enlarged_top_footprint():
    tree=ast.parse(textwrap.dedent(inspect.getsource(original.footprint_support)));count=0
    class Margin(ast.NodeTransformer):
        def visit_Constant(self,node):
            nonlocal count
            if isinstance(node.value,float) and node.value==.02:node.value=.03;count+=1
            return node
    tree=Margin().visit(tree)
    if count!=3:raise RuntimeError('Expected two longitudinal samples and one reported margin')
    namespace=original.footprint_support.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),__file__+':top_footprint','exec'),namespace)
    return namespace['footprint_support']


_footprint=enlarged_top_footprint()


def top_footprint_support(support_map,points,forward_world,time_s):
    frame,coverage=_footprint(support_map,points,forward_world,time_s)
    matches=bool(frame['valid'].all() and np.all(abs(frame['height_m']-points[:,2])<=.01))
    coverage.update(expected_top_height_matches=matches,complete=coverage['complete'] and matches)
    return frame,coverage


choose_top_jump=FunctionType(original.choose_observed_jump.__code__,dict(original.choose_observed_jump.__globals__,footprint_support=top_footprint_support),
    'choose_top_jump',original.choose_observed_jump.__defaults__,original.choose_observed_jump.__closure__)
choose_top_jump.__kwdefaults__=original.choose_observed_jump.__kwdefaults__
