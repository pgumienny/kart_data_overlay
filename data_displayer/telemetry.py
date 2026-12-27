"""Load telemetry CSVs and sample them on the video's time base.

Two layouts are understood, and told apart by their header row:

* the raw AiM / MyChron export: "Time" counts from the start of the logger
  session, so the sync offset has to be added to get video time;
* kart_video_sync's overlay CSV: "time (ms)" is already video time, so the
  offset (which is still in the file name) must NOT be added again.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .delta import Trace
from .laps import Laps, add_missed_laps, from_beacons, from_lap_column, read_beacons, \
    shortcut_laps

MAX_GAP_S = 1.0          # do not interpolate across holes longer than this
CONFLICT_RPM = 300.0     # median RPM difference at which two files disagree

TO_KMH = {"km/h": 1.0, "kmh": 1.0, "kph": 1.0, "m/s": 3.6, "mph": 1.609344}
GAUGES = ("speed", "rpm", "g_lat", "g_lon")
POSITION = ("lat", "lon")            # optional; NaN when the file has none
CHANNELS = GAUGES + POSITION


class TelemetryError(ValueError):
    pass


@dataclass
class Segment:
    """One CSV file. Speed in km/h, g_lat > 0 turning right, g_lon > 0 accelerating."""
    path: Path
    t: np.ndarray        # video time, s
    data: dict           # channel -> array
    aligned: bool        # True if the file was already on video time
    laps: Laps | None = None

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0])

    def sample(self, times):
        """Interpolate all channels at `times`; NaN outside the file and inside holes."""
        times = np.asarray(times, float)
        ok = (times >= self.t[0]) & (times <= self.t[-1])
        i = np.clip(np.searchsorted(self.t, times, side="right"), 1, len(self.t) - 1)
        ok &= (self.t[i] - self.t[i - 1]) <= MAX_GAP_S
        return {c: np.where(ok, np.interp(times, self.t, x), np.nan)
                for c, x in self.data.items()}


def _split_unit(cell):
    """'speed (m/s)' -> ('speed', 'm/s')"""
    name, _, unit = cell.partition("(")
    return name.strip().lower(), unit.rstrip(") ").strip()


def load_csv(path, offset=None):
    """Read a telemetry CSV. `offset` (s) is where telemetry t=0 falls in the video;
    it is required for raw AiM files and ignored for already aligned ones."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rd = csv.reader(fh)
        for row in rd:
            if len(row) < 3:
                continue
            if row[0] == "Time":
                aligned = False
                names = [c.strip().lower() for c in row]
                units = [u.strip() for u in next(rd, [])]
                break
            if row[0].strip().lower() == "time (ms)":
                aligned = True
                names, units = map(list, zip(*(_split_unit(c) for c in row)))
                break
        else:
            raise TelemetryError(f"{path.name}: no telemetry header row found")

        def col(*options):
            for name in options:
                if name in names:
                    return names.index(name)
            return None

        cols = {"speed": col("gps speed", "speed"), "rpm": col("rpm", "engine"),
                "g_lat": col("gps latacc"), "g_lon": col("gps lonacc"),
                "lat": col("gps latitude", "lat"), "lon": col("gps longitude", "lon")}
        for c in GAUGES:
            if cols[c] is None:
                raise TelemetryError(f"{path.name}: no column for {c}")
        need = [0, *(cols[c] for c in GAUGES)]
        lap_col = col("lap") if aligned else None
        rows = []
        for row in rd:
            try:
                values = [float(row[i]) for i in need]
            except (ValueError, IndexError):
                continue                     # blank or incomplete line
            try:
                values += [float(row[cols[c]]) for c in POSITION]
            except (ValueError, IndexError, TypeError):
                values += [np.nan, np.nan]
            try:
                values.append(float(row[lap_col]))
            except (ValueError, IndexError, TypeError):
                values.append(np.nan)
            rows.append(values)
    if len(rows) < 2:
        raise TelemetryError(f"{path.name}: no data rows")

    unit = units[cols["speed"]].lower() if cols["speed"] < len(units) else ""
    if unit not in TO_KMH:
        raise TelemetryError(f"{path.name}: unknown speed unit '{unit}'")

    a = np.array(rows)
    a = a[np.isfinite(a[:, :len(need)]).all(axis=1)]
    a = a[np.argsort(a[:, 0], kind="stable")]
    if aligned:
        t = a[:, 0] / 1000.0
    elif offset is None:
        raise TelemetryError(f"{path.name}: raw logger file, so a sync offset is needed")
    else:
        t = a[:, 0] + offset
    data = dict(zip(CHANNELS, a[:, 1:-1].T))
    data["speed"] = data["speed"] * TO_KMH[unit]
    no_fix = (data["lat"] == 0) & (data["lon"] == 0)
    for c in POSITION:
        data[c] = np.where(no_fix, np.nan, data[c])

    laps = None
    if aligned:
        if np.isfinite(a[:, -1]).all():
            laps = from_lap_column(t, a[:, -1], t[0] if offset is None else offset)
    else:
        head = read_beacons(path)
        if head:
            laps = from_beacons(*head, offset)
    return Segment(path, t, data, aligned, laps)


class Telemetry:
    """All telemetry for one video: one or more segments (a video can span several
    logger sessions). Where segments overlap, the longest one is used."""

    def __init__(self, segments):
        if not segments:
            raise TelemetryError("no telemetry segments")
        self.segments = sorted(segments, key=lambda s: -s.duration)

    def sample(self, times):
        out = {c: np.full(len(times), np.nan) for c in CHANNELS}
        for seg in self.segments:
            new = seg.sample(times)
            for c in CHANNELS:
                out[c] = np.where(np.isnan(out[c]), new[c], out[c])
        return out

    def coverage(self, duration):
        """Fraction of the video that has telemetry."""
        times = np.arange(0, max(duration, 1.0), 0.5)
        return float(np.mean(~np.isnan(self.sample(times)["speed"])))

    def conflicts(self):
        """Pairs of files that cover the same time but show different engine RPM,
        e.g. a leftover from an earlier sync with another offset."""
        bad = []
        for i, a in enumerate(self.segments):
            for b in self.segments[i + 1:]:
                lo, hi = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
                if hi - lo < 5:
                    continue
                times = np.arange(lo, hi, 0.25)
                d = np.abs(a.sample(times)["rpm"] - b.sample(times)["rpm"])
                if np.isfinite(d).any() and np.nanmedian(d) > CONFLICT_RPM:
                    bad.append((a.path, b.path))
        return bad

    def lap_sessions(self):
        """Lap data of each logger session in the video. A file that merges several
        sessions has a false lap where they join, so the separate files are preferred."""
        rejected = {b for _, b in self.conflicts()}
        chosen = []
        for s in reversed(self.segments):                    # shortest first
            if s.laps and s.path not in rejected and \
                    all(s.t[-1] <= c.t[0] + 1 or s.t[0] >= c.t[-1] - 1 for c in chosen):
                chosen.append(s)
        out = []
        for s in chosen:
            gps = s.t, s.data["lat"], s.data["lon"]
            laps = add_missed_laps(s.laps, *gps)
            seen = laps.crossings[laps.crossings <= s.t[-1] + 0.1]    # not after the video
            if len(seen):
                laps = replace(laps, crossings=seen, trace=Trace(*gps))
                out.append(replace(laps, shortcuts=shortcut_laps(laps, laps.trace)))
        return out

    def scale_limits(self, to_unit=1.0):
        """Round gauge maxima (speed in display units, rpm, g) that fit the data."""
        def top(x, q, step, least):
            return max(least, float(np.ceil(np.percentile(x, q) / step) * step))
        cat = {c: np.concatenate([s.data[c] for s in self.segments]) for c in GAUGES}
        return (top(cat["speed"] * to_unit, 99.95, 10, 20),
                top(cat["rpm"], 99.95, 500, 3000),
                top(np.hypot(cat["g_lat"], cat["g_lon"]), 99, 0.5, 1.0))
