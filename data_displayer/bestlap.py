"""Find the fastest lap on video and where to cut around it: from the middle of the last
corner before the lap to the beginning of the first corner after it."""

from dataclasses import dataclass

import numpy as np

CORNER_RADIUS_M = 25.0        # a corner is this tight or tighter ...
CORNER_ANGLE = np.radians(25)  # ... for at least this much turning; the rest is a bend
STRAIGHT_RADIUS_M = 130.0     # turning less than this is driving straight
SEARCH_S = 40.0               # how far from the line to look for a corner
FALLBACK_S = 5.0              # lead-in and lead-out when there is none
SMOOTH_S = 0.4


@dataclass
class Clip:
    lap: int                  # number as in the logger
    time: float               # lap time, s
    decimals: int
    start: float              # cut points in video time, s
    end: float
    lap_start: float
    lap_end: float
    faster_off_video: float | None = None   # session best, if the camera missed it


def corners(trace, start, end):
    """[(begin, middle, end)] in video time of the corners driven between two times."""
    inside = (trace.t >= start) & (trace.t <= end)
    t, xy = trace.t[inside], trace.xy[inside]
    if len(t) < 20:
        return []
    dt = float(np.median(np.diff(t)))
    n = max(1, round(SMOOTH_S / dt)) | 1
    v = np.gradient(xy, t, axis=0)
    speed = np.hypot(*v.T)
    rate = np.gradient(np.unwrap(np.arctan2(v[:, 0], v[:, 1])), t)
    rate[speed < 2] = 0                                      # no direction when standing
    rate = np.convolve(np.pad(rate, n // 2, "edge"), np.ones(n) / n, "valid")
    curve = rate / np.maximum(speed, 2)
    side = np.where(np.abs(curve) > 1 / STRAIGHT_RADIUS_M, np.sign(curve), 0)
    edges = np.nonzero(np.diff(side))[0] + 1
    out = []
    for i, j in zip(np.append(0, edges), np.append(edges, len(t))):
        if not side[i]:
            continue
        turned = np.cumsum(np.abs(rate[i:j])) * dt
        tight = np.abs(curve[i:j]) > 1 / CORNER_RADIUS_M
        if np.abs(rate[i:j])[tight].sum() * dt >= CORNER_ANGLE:
            middle = np.interp(turned[-1] / 2, turned, t[i:j])
            out.append((float(t[i]), float(middle), float(t[j - 1])))
    return out


def _corner_before(trace, when):
    """Middle of the last corner before a time, or None."""
    return next((m for _, m, _ in reversed(corners(trace, when - SEARCH_S, when + 5))
                 if m < when), None)


def _corner_after(trace, when):
    """Beginning of the first corner after a time, or None."""
    return next((b for b, _, _ in corners(trace, when - 5, when + SEARCH_S) if b > when), None)


def _usual_place(trace, lines, found):
    """Where on the track a corner found from each crossing of the line usually is. Single
    laps can miss a corner that is barely tight enough, so the laps vote."""
    places = [trace.at(c) for c in (found(trace, x) for x in lines) if c is not None]
    if not places:
        return None
    middle = np.median(places, axis=0)
    return min(places, key=lambda p: np.hypot(*(p - middle)))


def _passing(trace, place, start, end):
    """When the kart is closest to a place between two times; None if it isn't near it."""
    t = np.arange(start, end, 0.02)
    away = np.hypot(*(trace.at(t) - place).T)
    i = int(np.argmin(away))
    return float(t[i]) if away[i] < 15 else None


def cut_points(trace, laps, lap_start, lap_end, lead_in=None, lead_out=None):
    """(start, end) of the clip around a lap. laps: (number, start, end) of all timed laps of
    the session. lead_in / lead_out in seconds override the corners."""
    start = end = None
    if lead_in is None:
        place = _usual_place(trace, [a for _, a, _ in laps], _corner_before)
        if place is not None:
            start = _passing(trace, place, lap_start - SEARCH_S / 2, lap_start)
    if lead_out is None:
        place = _usual_place(trace, [b for _, _, b in laps], _corner_after)
        if place is not None:
            end = _passing(trace, place, lap_end, lap_end + SEARCH_S / 2)
    return (lap_start - (lead_in or FALLBACK_S) if start is None else start,
            lap_end + (lead_out or FALLBACK_S) if end is None else end)


def best_clips(telemetry, duration, lead_in=None, lead_out=None):
    """The fastest lap of each logger session that is completely on the video."""
    out = []
    for laps in sorted(telemetry.lap_sessions(), key=lambda x: x.start):
        timed = laps.timed_laps()
        filmed = [x for x in timed if x[1] >= 0 and x[2] <= duration]
        if not filmed:
            continue
        length = lambda x: x[2] - x[1]
        number, a, b = min(filmed, key=length)
        fastest = min(map(length, timed))
        start, end = cut_points(laps.trace, timed, a, b, lead_in, lead_out)
        out.append(Clip(number, b - a, laps.decimals, max(0.0, start), min(duration, end), a, b,
                        fastest if fastest < b - a - 1e-6 else None))
    return out
