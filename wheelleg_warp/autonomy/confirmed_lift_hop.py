"""Confirm JUMP departure geometrically while keeping contact estimates truthful."""
from types import FunctionType
import ast,inspect,textwrap
import numpy as np
from wheelleg_warp.autonomy.prepared_heading_hop import prepared_heading_control
from wheelleg_warp.autonomy.gap_hop import GapHop


def confirmed_tree(tree):
    target=ast.parse("airborne or bool(getattr(d, 'thrust_stop_requested', False))",mode='eval').body;count=0
    class Departure(ast.NodeTransformer):
        def visit_BoolOp(self,node):
            nonlocal count
            if ast.dump(node)==ast.dump(target):
                node.values[0]=ast.parse('airborne and d.jump_lift_confirmed',mode='eval').body;count+=1
            return self.generic_visit(node)
    tree=Departure().visit(tree)
    if count!=1:raise RuntimeError('Expected one JUMP contact-loss/velocity-stop expression')
    return tree


def confirmed_factory():
    tree=ast.parse(textwrap.dedent(inspect.getsource(prepared_heading_control)));count=0
    class Insert(ast.NodeTransformer):
        def visit_Assign(self,node):
            nonlocal count
            if any(isinstance(t,ast.Name) and t.id=='namespace' for t in node.targets):
                count+=1;return [ast.parse('tree = _confirmed_tree(tree)').body[0],node]
            return node
    tree=Insert().visit(tree);assert count==1
    namespace=dict(prepared_heading_control.__globals__,_confirmed_tree=confirmed_tree)
    exec(compile(ast.fix_missing_locations(tree),__file__+':classic_factory','exec'),namespace)
    return namespace['prepared_heading_control']


make_control=confirmed_factory()


class ConfirmedLiftGapHop(GapHop):
    def configure(self,parameters):
        super().configure(parameters);self._classic=make_control(parameters.force_scale,2.)

    def _run_classic(self,model,feedback,state,residual=None):
        feedback.jump_lift_confirmed=bool(np.min(self.contact_reference['wheel_clearance'])>=.003)
        return super()._run_classic(model,feedback,state,residual=residual)
