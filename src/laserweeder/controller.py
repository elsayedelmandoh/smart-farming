"""Shot scheduling for a two-axis head: slew, settle, dwell, and the number of
targets per minute that leaves you with."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServoSpec:
    max_speed_deg_s: float = 350.0   # hobby servo, about 0.17 s per 60 degrees
    resolution_deg: float = 0.30     # one step of the position command
    settle_s: float = 0.030          # ringing after the move
    pan_limit_deg: float = 45.0
    tilt_limit_deg: float = 60.0


@dataclass
class Shot:
    target_id: int
    pan_deg: float
    tilt_deg: float
    slew_s: float
    settle_s: float
    dwell_s: float
    t_start: float
    t_end: float


def _quantise(angle: float, step: float) -> float:
    return round(angle / step) * step


def plan(targets: list[tuple[int, float, float]], servo: ServoSpec = ServoSpec(),
         dwell_s: float = 0.15, start: tuple[float, float] = (0.0, 75.0)):
    """Greedy nearest-neighbour tour over the targets, then per-shot timing."""
    remaining = list(targets)
    pan, tilt = start
    shots: list[Shot] = []
    t = 0.0
    while remaining:
        best = min(remaining, key=lambda tg: max(abs(tg[1] - pan), abs(tg[2] - tilt)))
        remaining.remove(best)
        tid, tpan, ttilt = best
        tpan = _quantise(tpan, servo.resolution_deg)
        ttilt = _quantise(ttilt, servo.resolution_deg)
        slew = max(abs(tpan - pan), abs(ttilt - tilt)) / servo.max_speed_deg_s
        t += slew + servo.settle_s
        shots.append(Shot(tid, tpan, ttilt, slew, servo.settle_s, dwell_s, t, t + dwell_s))
        t += dwell_s
        pan, tilt = tpan, ttilt
    n = len(shots)
    return shots, {
        "n_targets": n,
        "total_s": t,
        "targets_per_min": (n / t * 60.0) if t > 0 else 0.0,
        "mean_slew_s": (sum(s.slew_s for s in shots) / n) if n else 0.0,
        "dwell_s": dwell_s,
        "settle_s": servo.settle_s,
    }


def out_of_reach(targets, servo: ServoSpec = ServoSpec()) -> list[int]:
    return [tid for tid, pan, tilt in targets
            if abs(pan) > servo.pan_limit_deg or tilt > servo.tilt_limit_deg]
