"""Conditional high-level requests for classical execution, with no retired Step or motor output."""
from dataclasses import dataclass
import ast
import inspect
import math
import numpy as np
from . import high_level_actions as likelihood

CONTRACT = 'classic_multiskill_requests_development_v1'
MODES = ('Roll', 'AdjustLegs', 'StandLow', 'JumpMoving', 'JumpStaticHigh', 'JumpTop', 'JumpGap')
MODE_INDEX = {name:index for index,name in enumerate(MODES)}
MODE_SKILLS = ('Roll', 'AdjustLegs', 'Roll', 'Jump', 'Jump', 'Jump', 'Jump')
POSTURE = ('mean_length_m', 'leg_asymmetry', 'roll_rad')
PARAMETERS = (('speed_m_s', 'yaw_rate_rad_s', *POSTURE), POSTURE, (),
    ('clearance_margin_m', 'launch_preference'), (), (), ())
WIDTH = max(map(len, PARAMETERS))
LOWER = np.zeros((len(MODES), WIDTH), np.float32)
UPPER = np.zeros_like(LOWER)
LOWER[0], UPPER[0] = [-.4, -.3, .15, -1., -math.radians(5.)], [.4, .3, .30, 1., math.radians(5.)]
LOWER[1, :3], UPPER[1, :3] = [.15, -1., -math.radians(5.)], [.30, 1., math.radians(5.)]
LOWER[3, :2], UPPER[3, :2] = [.02, -1.], [.08, 1.]

# Reuse the likelihood implementation with this request schema, not its retired action meanings.
_namespace = dict(likelihood.__dict__, __name__=__name__, MODES=MODES, MODE_SKILLS=MODE_SKILLS,
    PARAMETERS=PARAMETERS, WIDTH=WIDTH)
_source=inspect.getsource(likelihood.SkillParameterDistribution).replace('B×6 floating skill logits required',f'B×{len(MODES)} floating skill logits required')
exec(compile(ast.parse(_source), __file__, 'exec'), _namespace)
SkillParameterDistribution = _namespace['SkillParameterDistribution']
ppo_surrogate_loss = likelihood.ppo_surrogate_loss


@dataclass(frozen=True)
class Request:
    mode: str
    parameters: dict

    def as_dict(self):
        return dict(mode=self.mode, skill=MODE_SKILLS[MODES.index(self.mode)], parameters=dict(self.parameters))


def decode_request(value, lower=LOWER, upper=UPPER):
    if not isinstance(value, dict) or set(value) != {'mode', 'skill', 'parameters'} or value['mode'] not in MODES:
        raise ValueError('Named current skill request required')
    index = MODES.index(value['mode']); names = PARAMETERS[index]; p = value['parameters']
    if value['skill'] != MODE_SKILLS[index] or not isinstance(p, dict) or set(p) != set(names):
        raise ValueError('Mode-specific parameters required; Step and motor actions are not accepted')
    converted = {}
    for j, name in enumerate(names):
        x = p[name]
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (float, int, np.floating, np.integer)) or not math.isfinite(x):
            raise ValueError('Finite task parameter required: '+name)
        if not float(lower[index, j])-1e-7 <= x <= float(upper[index, j])+1e-7:
            raise ValueError('Request outside the declared parameter domain: '+name)
        converted[name] = float(x)
    return Request(value['mode'], converted)


def ground_command(request):
    if request.mode == 'StandLow':
        return dict(mode='Roll',skill='Roll',parameters=dict(speed_m_s=0.,yaw_rate_rad_s=0.,left_length_m=.15,right_length_m=.15,roll_rad=0.))
    p = request.parameters
    mean = float(np.clip(p['mean_length_m'], .15, .30))
    span = min(.05, 2*(mean-.15), 2*(.30-mean))
    difference = p['leg_asymmetry']*span
    parameters = dict(left_length_m=mean+difference/2, right_length_m=mean-difference/2, roll_rad=p['roll_rad'])
    if request.mode == 'Roll':
        parameters.update(speed_m_s=p['speed_m_s'], yaw_rate_rad_s=p['yaw_rate_rad_s'])
    return dict(mode=request.mode, skill=request.mode, parameters=parameters)


def named_request(mode, **parameters):
    return dict(mode=mode, skill=MODE_SKILLS[MODES.index(mode)], parameters=parameters)
