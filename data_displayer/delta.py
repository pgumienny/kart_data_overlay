"""Live time difference to a reference lap, compared at the same place on the track."""

import numpy as np

OFF_TRACK_M = 12.0        # further than this from the reference line there is no delta
AHEAD_M, BEHIND_M = 15.0, 5.0


class Trace:
    """The kart's GPS track in metres over video time."""

    def __init__(self, t, lat, lon):
        ok = np.isfinite(lat) & np.isfinite(lon)
        self.t = t[ok]
        lat, lon = lat[ok], lon[ok]
        self.xy = np.empty((0, 2))
        if len(lat):
            lat0 = np.median(lat)
            self.xy = np.column_stack([(lon - np.median(lon)) * 111_320 * np.cos(np.radians(lat0)),
                                       (lat - lat0) * 111_320])

    def at(self, t):
        """Position(s) at the given time(s)."""
        return np.stack([np.interp(t, self.t, self.xy[:, i]) for i in (0, 1)], axis=-1)

    def cut(self, start, end):
        """Times and positions from start to end, with exact end points."""
        inside = (self.t > start) & (self.t < end)
        t = np.concatenate([[start], self.t[inside], [end]])
        return t, self.at(t)


def delta_curve(trace, lap, reference):
    """(times, delta) for `lap`; both laps are (start, end) in video time. Positive means
    slower than the reference lap; NaN where the kart is away from its line."""
    if len(trace.t) < 2 or trace.t[0] > reference[0] + 0.5 or trace.t[-1] < reference[1] - 0.5:
        return None                                    # no GPS for the whole reference lap
    rt, rp = trace.cut(*reference)
    step = np.diff(rp, axis=0)
    length = np.hypot(*step.T)
    keep = np.append(True, length > 1e-3)              # standing still has no direction
    rt, rp = rt[keep], rp[keep]
    if len(rp) < 10:
        return None
    step = np.diff(rp, axis=0)
    length = np.hypot(*step.T)
    dist = np.append(0.0, np.cumsum(length))
    ref_elapsed = rt - rt[0]

    t, p = trace.cut(*lap)
    moved = np.append(0.0, np.hypot(*np.diff(p, axis=0).T))
    out = np.full(len(t), np.nan)
    at, since = 0.0, 0.0            # distance reached on the reference, metres driven since
    for k in range(len(t)):
        since += moved[k]
        # Look only near the place reached so far: elsewhere the track may pass close by.
        i = max(0, np.searchsorted(dist, at - BEHIND_M) - 1)
        j = min(len(length), np.searchsorted(dist, at + AHEAD_M + 1.5 * since) + 1)
        a, d, n = rp[i:j], step[i:j], length[i:j]
        f = np.clip(((p[k] - a) * d).sum(axis=1) / n ** 2, 0, 1)
        away = np.hypot(*(p[k] - a - f[:, None] * d).T)
        m = int(np.argmin(away))
        if away[m] > OFF_TRACK_M:
            continue
        at, since = dist[i + m] + f[m] * n[m], 0.0
        out[k] = (t[k] - t[0]) - np.interp(at, dist, ref_elapsed)
    return t, out
