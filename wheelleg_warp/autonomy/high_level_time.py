"""Actual-time macro returns/GAE; no implicit per-skill unit-duration assumption."""
import math
import torch


def discounted_rate_return(rates,intervals_s,*,gamma=.99,reference_s=.1,terminal_bonus=0.):
    """Exact integral of piecewise-constant reward rates plus an end-time impulse."""
    if (rates.ndim!=1 or rates.shape!=intervals_s.shape or not len(rates)
        or rates.device!=intervals_s.device or rates.dtype!=intervals_s.dtype
        or not rates.dtype.is_floating_point or not torch.isfinite(rates).all() or not torch.isfinite(intervals_s).all()
        or (intervals_s<=0).any() or not 0<gamma<=1 or not math.isfinite(reference_s) or reference_s<=0
        or not math.isfinite(terminal_bonus)):
        raise ValueError('Finite matched reward rates and positive actual intervals required')
    decay=-math.log(gamma)/reference_s
    starts=intervals_s.cumsum(0)-intervals_s
    weights=intervals_s if decay==0 else -torch.expm1(-decay*intervals_s)/decay
    return (rates*weights*torch.exp(-decay*starts)).sum()+terminal_bonus*torch.exp(-decay*intervals_s.sum())


@torch.no_grad()
def duration_gae(rewards,values,next_values,durations_s,terminated,truncated,*,gamma=.99,trace_lambda=.95,reference_s=.1,allow_instant_endpoint=False):
    """T×B actual decision intervals; rewards already discounted within each macro.

    True termination removes bootstrap. Time-limit truncation keeps the terminal
    observation's value but stops the trace; never use a reset observation value.
    """
    floats=(rewards,values,next_values,durations_s)
    if (rewards.ndim!=2 or not rewards.numel() or any(x.shape!=rewards.shape for x in (*floats,terminated,truncated))
        or not rewards.dtype.is_floating_point or any(x.dtype!=rewards.dtype or x.device!=rewards.device for x in floats)
        or terminated.dtype!=torch.bool or truncated.dtype!=torch.bool or terminated.device!=rewards.device or truncated.device!=rewards.device
        or any(not torch.isfinite(x).all() for x in floats) or (durations_s<0).any() or ((durations_s==0) & ~(allow_instant_endpoint & (terminated|truncated))).any()
        or not 0<gamma<=1 or not 0<=trace_lambda<=1 or not math.isfinite(reference_s) or reference_s<=0):
        raise ValueError('Matched finite T×B transitions,positive durations and boolean episode flags required')
    discount=gamma**(durations_s/reference_s)
    trace=trace_lambda**(durations_s/reference_s)
    delta=rewards+discount*next_values*(~terminated)-values
    advantage=torch.empty_like(rewards);future=torch.zeros_like(rewards[0])
    for i in range(len(rewards)-1,-1,-1):
        future=delta[i]+discount[i]*trace[i]*(~(terminated[i]|truncated[i]))*future
        advantage[i]=future
    return advantage,advantage+values
