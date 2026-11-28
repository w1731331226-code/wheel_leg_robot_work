"""Simulation outcome channels: execution feedback is not physical task success."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeOutcome:
    success: bool
    terminated: bool
    truncated: bool
    reason: str
    failure_reasons: tuple[str, ...]
    controlled_stop_verified: bool = False


def execution_outcome(*, refusal_reason=None, executor_fault=None, software_exception=None,
                      physical_failures=(), task_completed=False, sampling_cut=False, controlled_stop_verified=False):
    """Scoring-only entry. The caller supplies original physical assessment results."""
    if any(type(value) is not bool for value in (task_completed, sampling_cut, controlled_stop_verified)):
        raise ValueError('Explicit physical completion and collection-cut flags required')
    if any(not isinstance(reason, str) or not reason for reason in physical_failures):
        raise ValueError('Named physical failures required')
    failures = list(physical_failures)
    if software_exception:
        failures.append('software_error')
    if executor_fault:
        failures.append('executor_failure:'+executor_fault)
    if failures:
        return EpisodeOutcome(False, True, False, failures[0], tuple(failures), controlled_stop_verified)
    if task_completed:
        return EpisodeOutcome(True, True, False, 'physical_task_complete', (), controlled_stop_verified)
    if sampling_cut:
        return EpisodeOutcome(False, False, True, 'sampling_cut', (), controlled_stop_verified)
    if refusal_reason:
        return EpisodeOutcome(False, False, False, 'request_refused:'+refusal_reason, (), controlled_stop_verified)
    return EpisodeOutcome(False, False, False, 'executing', (), controlled_stop_verified)


def completed_report_outcome(report):
    """Translate an independently scored, finished simulation record without upgrading its result."""
    reason = report['stop_reason']
    exception = report.get('software_exception') or ('reported_software_exception' if reason == 'software_exception' else None)
    fault = report.get('executor_failure')
    horizon = reason in ('horizon', 'time_limit')
    incomplete = () if report['task_completed'] or exception or fault or horizon else ('incomplete_termination:'+str(reason),)
    brake = report.get('braking')
    return execution_outcome(task_completed=report['task_completed'], software_exception=exception,
        executor_fault=fault, physical_failures=incomplete, sampling_cut=horizon,
        controlled_stop_verified=bool(brake and brake['task_completed']))
