"""Full-task reward rates for the existing actual-duration collector; no motor-policy training."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RewardContract:
    version: str = 'full_route_reward_development_v2'
    gamma_per_second: float = .995
    lambda_per_second: float = .95
    reference_s: float = .1
    time_cost_per_s: float = .30
    positive_work_cost_per_J: float = .005
    accepted_skill_switch_cost: float = .05
    success_bonus: float = 15.
    failure_bonus: float = -15.

    @property
    def gamma(self):
        return self.gamma_per_second**self.reference_s

    @property
    def trace_lambda(self):
        return self.lambda_per_second**self.reference_s


DEFAULT = RewardContract()


class FullRouteReward:
    def __init__(self, initial_goal_distance_m, contract=DEFAULT):
        values = (initial_goal_distance_m, contract.gamma_per_second, contract.lambda_per_second,
            contract.reference_s, contract.time_cost_per_s, contract.positive_work_cost_per_J,
            contract.accepted_skill_switch_cost, contract.success_bonus, contract.failure_bonus)
        if (not all(math.isfinite(x) for x in values) or initial_goal_distance_m <= 0
            or not 0 < contract.gamma_per_second <= 1 or not 0 <= contract.lambda_per_second <= 1
            or contract.reference_s <= 0 or min(contract.time_cost_per_s, contract.positive_work_cost_per_J,
                contract.accepted_skill_switch_cost) < 0 or contract.success_bonus <= 0 or contract.failure_bonus >= 0):
            raise ValueError('Finite physical-distance normalization and ordered reward settings required')
        self.initial_distance = float(initial_goal_distance_m)
        self.previous_potential = -1.
        self.contract = contract
        self.decay = -math.log(contract.gamma_per_second)
        self.closed = False

    def tick(self, duration_s, goal_distance_m, positive_work_J, outcome, *, accepted_skill_switch=False):
        """Trusted consecutive physical intervals; work is measured mechanical E+, not battery energy."""
        c = self.contract
        discount = c.gamma_per_second**duration_s
        weight = duration_s if self.decay == 0 else -math.expm1(-self.decay*duration_s)/self.decay
        potential = 0. if outcome.terminated else -goal_distance_m/self.initial_distance
        shaping = discount*potential-self.previous_potential
        switch = c.accepted_skill_switch_cost if accepted_skill_switch else 0.
        rate = -c.time_cost_per_s-c.positive_work_cost_per_J*positive_work_J/duration_s+(shaping-switch)/weight
        bonus = (c.success_bonus if outcome.success else c.failure_bonus) if outcome.terminated else 0.
        self.previous_potential = potential
        self.closed = outcome.terminated or outcome.truncated
        return dict(reward_rate=rate, terminal_bonus=bonus, potential_increment=shaping,
            time_cost=c.time_cost_per_s*duration_s, positive_work_cost=c.positive_work_cost_per_J*positive_work_J,
            switch_cost=switch, terminated=outcome.terminated, truncated=outcome.truncated)
