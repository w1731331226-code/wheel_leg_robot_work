"""A new public-input actor/critic and conditional sampler; no optimizer or training admission."""
import numpy as np
import torch
from torch import nn
from .terrain_entry import FEATURES as TERRAIN_ENTRY_FIELDS
from . import multiskill_observation as observation, multiskill_actions as action

CONTRACT = 'public_classic_multiskill_decision_development_v1'
FEEDBACK_FIELDS = tuple([f'request_{name}' for name in action.MODES] +
    [f'parameter_{i}' for i in range(action.WIDTH)] +
    ['request_present', 'request_pending', 'request_accepted', 'request_continued', 'request_rejected', 'request_age_s'])
PLAN_FIELDS = ('front_measured', 'height_m', 'front_distance_m', 'depth_upper_m',
    'route_known', 'route_extra_m', 'short_detour_preferred', 'alternative_required',
    'proposal_speed_m_s', 'proposal_yaw_rad_s', 'geometry_age_s', 'proposal_age_s', 'completed_jumps')
IMAGE_CHANNELS = 3*observation.HISTORY*len(observation.LAYERS)
BODY_WIDTH = (observation.HISTORY*(len(observation.PROPRIO_FIELDS)+len(observation.EXECUTION_FIELDS))+
    2*observation.HISTORY+6+3*observation.VISITS+len(FEEDBACK_FIELDS)+len(PLAN_FIELDS)+len(action.MODES))


def public_tensors(packet, *, device='cpu'):
    mapped = packet['base_contract'] == observation.MAPPED_CONTRACT
    if (packet['contract'] != CONTRACT or packet['base_contract'] not in (observation.CONTRACT, observation.MAPPED_CONTRACT)
            or mapped != ('mapped_terrain_entry' in packet)):
        raise ValueError('Current decision observation required; legacy Step-head observations are incompatible')
    valid = packet['surface_valid_history']
    images = np.concatenate([
        np.where(valid, np.clip(packet['surface_height_history_m']/.6, -1., 1.), 0.).reshape(-1, *observation.terrain.SHAPE),
        valid.astype(np.float32).reshape(-1, *observation.terrain.SHAPE),
        (packet['surface_age_history_s']/observation.terrain.MAX_AGE).reshape(-1, *observation.terrain.SHAPE)])
    names = ('proprio_history', 'execution_history', 'history_valid', 'history_dt_s', 'waypoints_relative_m',
        'waypoint_valid', 'visited_positions_relative_m', 'visited_valid', 'request_feedback', 'planning_features', 'request_allowed_modes')
    if mapped:
        names += ('mapped_terrain_entry',)
    body = np.concatenate([np.asarray(packet[name], np.float32).ravel() for name in names])
    if images.shape != (IMAGE_CHANNELS, *observation.terrain.SHAPE) or body.shape != (BODY_WIDTH + (len(TERRAIN_ENTRY_FIELDS) if mapped else 0),):
        raise ValueError('Current public tensor layout required')
    return torch.as_tensor(images, dtype=torch.float32, device=device), torch.as_tensor(body, device=device)


class PublicSkillActorCritic(nn.Module):
    def __init__(self, *, mapped_route=False):
        super().__init__()
        self.map_encoder = nn.Sequential(nn.Conv2d(IMAGE_CHANNELS, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(), nn.AdaptiveAvgPool2d((3, 2)), nn.Flatten())
        width = BODY_WIDTH + (len(TERRAIN_ENTRY_FIELDS) if mapped_route else 0)
        self.shared = nn.Sequential(nn.Linear(192+width, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU())
        self.skill_head = nn.Linear(128, len(action.MODES))
        self.parameter_head = nn.Linear(128, len(action.MODES)*action.WIDTH*2)
        self.value_head = nn.Linear(128, 1)

    def forward(self, image, body):
        hidden = self.shared(torch.cat([self.map_encoder(image), body], dim=1))
        return dict(skill_logits=self.skill_head(hidden),
            parameter_raw=self.parameter_head(hidden).reshape(-1, len(action.MODES), action.WIDTH, 2),
            value=self.value_head(hidden).squeeze(-1))


@torch.no_grad()
def sample_request(model, packet):
    device = next(model.parameters()).device
    image, body = public_tensors(packet, device=device)
    heads = model(image[None], body[None])
    distribution = action.SkillParameterDistribution(heads['skill_logits'], heads['parameter_raw'],
        torch.as_tensor(packet['request_allowed_modes'], dtype=torch.bool, device=device)[None],
        torch.as_tensor(packet['parameter_lower'], device=device)[None],
        torch.as_tensor(packet['parameter_upper'], device=device)[None])
    mode, parameters = distribution.sample()
    return dict(request=distribution.named_request(int(mode[0]), parameters[0].cpu().numpy()),
        mode=int(mode[0]), parameters=parameters[0].cpu().numpy().copy(),
        old_log_probability=float(distribution.log_prob(mode, parameters)[0]), value=float(heads['value'][0]))
