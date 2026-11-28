"""Keep takeoff-side plane fitting behind the forward obstacle measurement region."""
import ast,inspect,textwrap
from wheelleg_warp.autonomy.obstacle_height import LidarObstacleHeight
from wheelleg_warp.autonomy.obstacle_geometry import LidarObstacleGeometry


def takeoff_side_measurement():
    source=inspect.getsource(LidarObstacleHeight.measure)
    tree=ast.parse(textwrap.dedent(source))
    target=ast.parse('points[:,0]<=.6',mode='eval').body
    matches=[n for n in ast.walk(tree) if ast.dump(n)==ast.dump(target)]
    if len(matches)!=1:raise RuntimeError('Expected one takeoff support forward-window comparison')
    matches[0].comparators[0].value=.25
    extent=ast.parse('np.min(np.ptp(support[:,:2],axis=0))<.2',mode='eval').body
    spans=[n for n in ast.walk(tree) if ast.dump(n)==ast.dump(extent)]
    if len(spans)!=1:raise RuntimeError('Expected one support-plane extent check')
    spans[0].comparators[0].value=.08
    namespace=LidarObstacleHeight.measure.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),__file__+':takeoff_side','exec'),namespace)
    return namespace['measure']


class TakeoffSideHeight(LidarObstacleHeight):
    measure=takeoff_side_measurement()


class TakeoffSideGeometry(LidarObstacleGeometry,TakeoffSideHeight):
    """The0.25m support edge stays behind the existing0.30m obstacle ROI."""
