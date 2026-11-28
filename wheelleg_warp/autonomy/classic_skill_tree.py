"""Fixed classical skill execution; no learned motor policy or torque actions.

The operating domain is the current nominal ellipsoid / known reference plane.
Numerical request bounds are development envelopes, not certified capability sets.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Roll:
    speed_m_s: float = 0.
    yaw_rate_rad_s: float = 0.
    route: str = 'direct'  # A detour still uses the same rolling controller.


@dataclass(frozen=True)
class AdjustLegs:
    length_m: float


@dataclass(frozen=True)
class Jump:
    profile: str  # Only the two existing nominal templates, not arbitrary heights.


@dataclass(frozen=True)
class Step:
    side: str


@dataclass(frozen=True)
class Cancel:
    pass


class ClassicSkillTree:
    contract = 'fixed_classic_skill_tree_v1'

    def __init__(self, *, available_skills=None, persist_leg_length=False):
        default = ('Roll', 'AdjustLegs', 'Jump')
        chosen = default if available_skills is None else tuple(available_skills)
        if ('Roll' not in chosen or len(set(chosen)) != len(chosen)
                or any(name not in default for name in chosen) or type(persist_leg_length) is not bool
                or (persist_leg_length and 'Jump' in chosen)):
            raise ValueError('Explicit subset of existing Roll/AdjustLegs/Jump required;Step remains unavailable')
        self.available_skills = chosen
        self.persist_leg_length = persist_leg_length
        self.leg_length_m = .30
        if chosen != default or persist_leg_length:
            self.contract = 'fixed_classic_explicit_library_and_leg_reference_v1'
        self.command = Roll()
        self.phase = 'DRIVE'
        self.events = []
        self.jump_start = self.jump_trigger = self.land_time = None
        self.committed = self.saw_cycle = False
        self.supported = False
        self.last_time = None
        self.failure = None
        self.command_since = self.phase_since = 0.

    def request(self, command, stamp):
        stamp = float(stamp)
        if not math.isfinite(stamp) or stamp < 0 or (self.last_time is not None and stamp < self.last_time-1e-9):
            raise ValueError('Request needs a finite current monotonic time')
        if isinstance(command, Roll):
            if not all(math.isfinite(v) for v in (command.speed_m_s, command.yaw_rate_rad_s)) or abs(command.speed_m_s) > .4 or abs(command.yaw_rate_rad_s) > .3 or command.route not in ('direct', 'detour'):
                raise ValueError('Roll development envelope exceeded')
        elif isinstance(command, AdjustLegs):
            if not math.isfinite(command.length_m) or not .28 <= command.length_m <= .30:
                raise ValueError('Leg length must be in the .28–.30m development envelope')
        elif isinstance(command, Jump):
            if command.profile not in ('stationary_nominal', 'forward_nominal'):
                raise ValueError('Only two existing nominal jump templates are available')
        elif isinstance(command, Step):
            if command.side not in ('L', 'R'):
                raise ValueError('Step side must be L/R')
        elif not isinstance(command, Cancel):
            raise TypeError('Named classical skill request required;no motor action vectors')
        reason = None
        if self.failure:
            reason = 'executor_fault'
        elif isinstance(command, Step):
            reason = 'mandatory_step_not_yet_implemented_and_admitted'
        elif not isinstance(command, Cancel) and type(command).__name__ not in self.available_skills:
            reason = 'skill_not_in_current_platform_library'
        elif self.committed or self.phase != 'DRIVE':
            reason = 'committed_execution_or_recovery'
        elif isinstance(self.command, Jump) and not isinstance(command, Cancel):
            reason = 'jump_approach_in_progress'
        elif isinstance(command, Jump) and not self.supported:
            reason = 'no_public_double_support_proxy'
        elif isinstance(command, Cancel) and not isinstance(self.command, Jump):
            reason = 'nothing_to_cancel'
        event = dict(time_s=stamp, request=type(command).__name__, parameters=vars(command),
                     accepted=reason is None, reason=reason)
        self.events.append(event)
        if reason:
            return event
        self.command = Roll() if isinstance(command, Cancel) else command
        self.command_since = stamp
        if isinstance(command, AdjustLegs):
            self.leg_length_m = command.length_m
        if isinstance(command, Jump):
            self.jump_start = stamp
            self.jump_trigger = stamp+.5
            self.land_time = None
            self.saw_cycle = False
        return event

    def before_control(self, state, stamp):
        stamp = float(stamp)
        if not math.isfinite(stamp) or (self.last_time is not None and stamp <= self.last_time):
            raise ValueError('Control clock must increase')
        self.last_time = stamp
        state.cmd_jump = state.cmd_jump_prepare = False
        if isinstance(self.command, Jump):
            state.cmd_vel = .6 if self.command.profile == 'forward_nominal' else 0.
            state.cmd_turn = state.leg_ref = 0.
            if self.land_time is not None and stamp >= self.land_time+1.:
                state.cmd_vel = 0.
            if not self.committed and stamp >= self.jump_trigger:
                state.cmd_jump = True
                self.committed = True
                self.events.append(dict(time_s=stamp, event='jump_committed'))
            if stamp-self.jump_start > 8. and not self.failure:
                self.failure = 'jump_execution_timeout'
                self.events.append(dict(time_s=stamp, event=self.failure))
                # Do not reset a flying controller to its ground phase on timeout.
        elif isinstance(self.command, AdjustLegs):
            state.cmd_vel = state.cmd_turn = 0.
            state.leg_ref = self.command.length_m-.30
        else:
            state.cmd_vel = self.command.speed_m_s
            state.cmd_turn = self.command.yaw_rate_rad_s
            state.leg_ref = self.leg_length_m-.30 if self.persist_leg_length else 0.

    def after_control(self, state, stamp, public_contact):
        if self.phase != state.jp:
            self.phase_since = float(stamp)
        self.phase = state.jp
        self.supported = bool(all(public_contact['contact']))
        if isinstance(self.command, Jump):
            self.saw_cycle |= state.jp in ('SQUAT', 'JUMP', 'FLY', 'LAND')
            if state.jp == 'LAND' and self.land_time is None:
                self.land_time = float(stamp)
            if self.saw_cycle and state.jp == 'DRIVE' and public_contact['support_recovery_candidate']:
                self.events.append(dict(time_s=float(stamp), event='public_execution_recovered',
                                        physical_success_claim=False))
                self.command = Roll()
                self.command_since = float(stamp)
                self.committed = False
        # Public proxies drive execution; separate physical scoring proves success.


# This adapter retains one continuous estimator/controller workspace across skills.
from wheelleg_warp.autonomy.sensor_jump_control import SensorJumpControl


class ClassicSkillExecutor(SensorJumpControl):
    def __init__(self, model):
        super().__init__(model, use_com_force=True, force_derivative_order=2,
                         immediate_model_unload=True)
        self.tree = ClassicSkillTree()

    def __call__(self, model, data, state):
        self.tree.before_control(state, data.time)
        super().__call__(model, data, state)
        self.tree.after_control(state, data.time, self.contact_estimate)
