"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale from estimated offered load and queued work, with delayed scale-down.

    ``running`` is the work served in the latest one-second replay tick. Across
    decision intervals, queue growth reveals work that was not served, so add
    positive queue growth to the served rate to estimate incoming work. A two
    second drain target keeps backlog from becoming a long tail after bursts.
    """
    previous_t = mem.get("previous_t")
    previous_waiting = mem.get("previous_waiting")
    elapsed = max(1.0, obs.t - previous_t) if previous_t is not None else float(DECIDE_EVERY)
    growth = 0.0 if previous_waiting is None else max(0.0, (obs.waiting - previous_waiting) / elapsed)
    offered_rps = max(float(obs.running), float(obs.running) + growth)
    previous_rate = mem.get("previous_rate")
    # Estimate a positive ramp from consecutive decision windows, then reserve
    # the work expected during this replica's cold start (lambda * T_cold).
    ramp_rps2 = 0.0 if previous_rate is None else max(0.0, (offered_rps - previous_rate) / elapsed)
    ramp_rps2 = min(ramp_rps2, 1.5)  # avoid treating one noisy sample as a sustained ramp
    mem["previous_t"] = obs.t
    mem["previous_waiting"] = obs.waiting
    mem["previous_rate"] = offered_rps

    # Pending replicas count toward the target; queued work is drained toward a
    # two-second wait target while the cold-start headroom protects the ramp.
    demand = offered_rps + ramp_rps2 * obs.cold_s + obs.waiting / 2.0
    desired = math.ceil(demand / max(1.0, obs.capacity))
    desired = max(MIN_WORKERS, min(MAX_WORKERS, desired))

    current = obs.ready + obs.starting
    history = mem.setdefault("queue_recs", [])
    history.append((obs.t, desired))
    history[:] = [(t, n) for t, n in history if obs.t - t <= 30]
    if desired < current:
        # Keep surplus capacity through short valleys; never shed capacity
        # while requests are queued.
        desired = current if obs.waiting else max(n for _, n in history)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
