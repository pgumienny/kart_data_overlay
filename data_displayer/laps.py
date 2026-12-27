"""Lap times from the logger's start/finish line crossings ("beacons")."""

import csv
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_LAP_S = 15.0          # shorter "laps" are the line triggering twice
LINE_REACH_M = 15.0       # how far from the crossing point a pass still counts


@dataclass
class Laps:
    """One logger session, in video time. Laps are numbered as the logger does:
    lap 1 is the out-lap, which has no lap time."""
    start: float
    end: float
    crossings: np.ndarray
    first: int = 1                  # number of the lap running at `start`
    decimals: int = 3               # how precisely the crossings are known
    trace: Any = None               # delta.Trace of the session, for the live delta
    shortcuts: frozenset = frozenset()   # laps (by crossing index) over a shorter route
    _shortest: float = field(init=False, repr=False)
    _last: list = field(init=False, repr=False)
    _best: list = field(init=False, repr=False)
    _best_lap: list = field(init=False, repr=False)

    def __post_init__(self):
        self.crossings = np.asarray(self.crossings, float)
        d = np.diff(self.crossings)
        real = d[d >= MIN_LAP_S]
        shortest = self._shortest = max(MIN_LAP_S, np.median(real) / 2) if len(real) else np.inf
        # last and best lap as they stand after each crossing
        n = min(1, len(self.crossings)) + 1
        self._last, self._best, self._best_lap = [None] * n, [None] * n, [None] * n
        for i, lap in enumerate(d):
            ok = lap >= shortest
            best, best_lap = self._best[-1], self._best_lap[-1]
            if ok and i not in self.shortcuts and (best is None or lap < best):
                best, best_lap = float(lap), (self.crossings[i], self.crossings[i + 1])
            self._last.append(float(lap) if ok else self._last[-1])
            self._best.append(best)
            self._best_lap.append(best_lap)

    @property
    def best(self):
        return self._best[-1]

    def timed_laps(self):
        """[(lap number, start, end)] of all laps that can be the best lap."""
        c = self.crossings
        return [(self.first + i + 1, float(c[i]), float(c[i + 1])) for i in range(len(c) - 1)
                if c[i + 1] - c[i] >= self._shortest and i not in self.shortcuts]

    def current(self, t):
        """(start, end) of the timed lap running at t, or None."""
        n = int(np.searchsorted(self.crossings, t, side="right"))
        if not n or not self.start <= t <= self.end:
            return None
        return self.crossings[n - 1], self.crossings[n] if n < len(self.crossings) else self.end

    def best_lap(self, t, whole_session=False):
        """(start, end) of the best lap completed by time t, or of the whole session."""
        n = int(np.searchsorted(self.crossings, t, side="right"))
        return self._best_lap[-1 if whole_session else n]

    def state(self, t):
        """(lap number, running time, last lap, best lap so far). Number and running time
        are None outside the session, the running time also if the lap's start is unknown."""
        n = int(np.searchsorted(self.crossings, t, side="right"))
        last, best = self._last[n], self._best[n]
        if not self.start <= t <= self.end:
            return None, None, last, best
        if n:
            running = t - self.crossings[n - 1]
        else:
            running = t - self.start if self.first == 1 else None
        return self.first + n, running, last, best


def from_beacons(beacons, duration, offset):
    """Laps from a logger file's header. Its last "beacon" is just the end of the
    session, not a crossing."""
    real = [b + offset for b in beacons if b < duration - 0.1]
    return Laps(offset, offset + duration, real)


def from_lap_column(t, lap, start):
    """Laps from the lap number column of kart_video_sync's overlay CSV, where a crossing
    is only known to the next sample."""
    i = np.nonzero(np.diff(lap) > 0)[0] + 1
    return Laps(start, float(t[-1]), t[i], int(lap[0]), decimals=1)


def shortcut_laps(laps, trace):
    """Laps clearly shorter in metres than usual: the kart took another road, so their
    times don't compare. The logger counts them as normal laps."""
    c = laps.crossings
    length = {i: float(np.hypot(*np.diff(trace.cut(c[i], c[i + 1])[1], axis=0).T).sum())
              for i in range(len(c) - 1)
              if len(trace.t) and c[i] >= trace.t[0] - 0.5 and c[i + 1] <= trace.t[-1] + 0.5
              and c[i + 1] - c[i] >= laps._shortest}
    if len(length) < 3:
        return frozenset()
    usual = np.median(list(length.values()))
    return frozenset(i for i, m in length.items() if m < 0.93 * usual)


def read_beacons(path):
    """(beacons, duration) from an AiM file's header, or None. Reads only the header."""
    head = {}
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            for i, row in enumerate(csv.reader(fh)):
                if i > 40 or (row and row[0] == "Time" and len(row) > 2):
                    break
                if row:
                    head[row[0]] = row[1:]
        beacons = [float(b) for b in head["Beacon Markers"] if b]
        duration = float(head["Duration"][0])
    except (OSError, KeyError, IndexError, ValueError, csv.Error):
        return None
    # Beacons have six digits, so only 0.01 s after 1000 s; the lap times are always exact.
    try:
        summed = np.cumsum([_seconds(x) for x in head.get("Segment Times", []) if x])
        if len(summed) == len(beacons) and np.all(np.abs(summed - beacons) < 0.03):
            beacons = summed.tolist()
    except ValueError:
        pass
    return beacons, duration


def _seconds(text):
    """'1:33.585' -> 93.585"""
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def exact_laps(laps, last_sample, offset, logger_files):
    """Replace crossings read from a lap column by the exact ones in the logger file it
    was made from, recognised by having all its crossings at the same places."""
    for path in logger_files:
        head = read_beacons(path)
        if not head:
            continue
        found = from_beacons(*head, offset)
        c = found.crossings
        inside = c[(c > laps.start) & (c <= last_sample)]
        if len(inside) and len(inside) == len(laps.crossings) \
                and last_sample <= found.end + 0.1 \
                and np.all(np.abs(laps.crossings - inside - 0.025) < 0.035):
            return found
    return laps


def add_missed_laps(laps, t, lat, lon):
    """If the logger saw the line but timed no lap (it ignores passes in the other
    direction), count the passes of that same spot in the GPS track instead."""
    if laps.best is not None or not len(laps.crossings) or not np.isfinite(lat).any():
        return laps
    x = (lon - np.nanmedian(lon)) * 111_320 * np.cos(np.radians(np.nanmedian(lat)))
    y = (lat - np.nanmedian(lat)) * 111_320
    t0 = laps.crossings[-1]
    at = lambda when: np.array([np.interp(when, t, x), np.interp(when, t, y)])
    ahead = at(t0 + 0.2) - at(t0 - 0.2)
    if not np.hypot(*ahead) > 0.5:
        return laps
    ahead /= np.hypot(*ahead)
    p = np.column_stack([x, y]) - at(t0)
    along, aside = p @ ahead, p @ [ahead[1], -ahead[0]]
    near = (np.abs(aside[1:]) < LINE_REACH_M) & (t[1:] > t0 + 1) & (np.diff(t) < 1)
    a, b = along[:-1], along[1:]
    passes = [np.nonzero(near & (a < 0) & (b >= 0))[0], np.nonzero(near & (a >= 0) & (b < 0))[0]]
    i = max(passes, key=len)
    times = t[i] + (t[i + 1] - t[i]) * a[i] / (a[i] - b[i])
    keep = []
    for c in times:
        if not keep or c - keep[-1] >= MIN_LAP_S:
            keep.append(c)
    if len(keep) < 2:
        return laps
    return Laps(laps.start, laps.end, np.append(laps.crossings, keep), laps.first, decimals=2)
