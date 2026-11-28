"""Evaluate the classic forward-leg stop in the local heading of an official route."""
import numpy as np


def wave_exit_brake(remaining, forward_speed, previous_command, cruise, request, stamp):
    """Hold the exit speed until the braking point; keep a stop request latched."""
    if cruise is None:
        cruise = max(.4, previous_command)
    # The existing forward-leg stop triggers 105 mm before the goal at 0.4 m/s.
    braking_distance = max(.04, .105 * (max(0., forward_speed) / .4)**2)
    if request is None and remaining <= braking_distance:
        request = stamp
    return cruise, request


def measure_braking(a, request_s, dt):
    stamps = a['time']
    result = dict(request_time_s=request_s, complete=False)
    if request_s is None:
        return result
    zero = np.flatnonzero((stamps >= request_s) & (a['cmd_vel'] == 0.))
    if not len(zero):
        return result
    first = zero[0]
    speed = np.linalg.norm(a['qvel'][:,:3], axis=1)
    below = np.flatnonzero((stamps >= stamps[first]) & (speed <= .05))
    bouts = np.split(below,np.flatnonzero(np.diff(below)>1)+1)
    settled = next((group for group in bouts if len(group)*dt >= .5), None)
    if settled is None:
        return result
    end = settled[0]
    yaw = a['attitude'][first,2]
    direction = np.array([np.cos(yaw),np.sin(yaw)])
    measured = a['leg_forward_actual_m'][first:end+1]
    increase = measured-measured[0]
    peak = int(np.argmax(increase.min(axis=1)))
    window = slice(first,end+1)
    loaded = (a['wheel_normal_magnitude'][window]>1.).all(axis=1)
    pitch = float(np.rad2deg(abs(a['attitude'][:,1]).max()))
    entry_speed = float(a['qvel'][first,:2]@direction)
    result.update(effective_command_time_s=float(stamps[first]), entry_forward_speed_m_s=entry_speed,
                  stopping_time_s=float(stamps[end]-stamps[first]),
                  stopping_distance_m=float((a['qpos'][end,:2]-a['qpos'][first,:2])@direction),
                  extension_increase_m=increase[peak].tolist(), forward_offset_m=measured[peak].tolist(),
                  peak_time_after_request_s=float(stamps[first+peak]-stamps[first]),
                  speed_at_peak_m_s=float(speed[first+peak]), both_loaded_fraction=float(loaded.mean()),
                  wheel_slip_distance_m=(abs(a['wheel_tangential_slip_speed'][first:end])*dt).sum(0).tolist(),
                  whole_route_pitch_peak_deg=pitch,
                  complete=bool(entry_speed>.05 and (increase[peak]>0).all() and (measured[peak]>0).all()
                                and speed[first+peak]>.05 and pitch<5.))
    return result
