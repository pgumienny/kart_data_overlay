"""Draw the track map: the driven route coloured by speed, and a dot at the kart."""

import numpy as np
from PIL import Image, ImageDraw

from .hud import PANEL, SS, disc

BOX = (680, 440)                  # largest map size in design units (pixels at 2160p)
PAD = 46
LINE, EDGE = 13, 23               # width of the route and of its dark outline
DOT_R = 20
MOVING_KMH = 5.0                  # parked: GPS wanders, and there is no route to show
MIN_EXTENT_M = 30.0
MAX_STEP_M = 10.0                 # a longer jump between samples is not a driven line
CELL_M = 4.0                      # laps are averaged in cells of this size for the colour
SPEED_STOPS = [(0.0, (60, 214, 90)), (0.5, (250, 222, 60)), (1.0, (255, 74, 48))]


def _local_mean(x, y, speed):
    """Average speed of all laps around each point (3 x 3 cells), so that every place gets
    one colour; otherwise laps drawn on top of each other look speckled."""
    i = np.round((x - x.min()) / CELL_M).astype(int) + 1
    j = np.round((y - y.min()) / CELL_M).astype(int) + 1
    total, count = np.zeros((2, i.max() + 2, j.max() + 2))
    np.add.at(total, (i, j), speed)
    np.add.at(count, (i, j), 1)
    near = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return sum(total[i + a, j + b] for a, b in near) / sum(count[i + a, j + b] for a, b in near)


class TrackMap:
    def __init__(self, scale, runs):
        """runs: [(lat, lon, speed)] arrays, one entry per logger file, in time order."""
        lat = np.concatenate([r[0] for r in runs])
        lon = np.concatenate([r[1] for r in runs])
        self.lat0, self.lon0 = np.median(lat), np.median(lon)
        self.m_per_lon = 111_320 * np.cos(np.radians(self.lat0))
        x, y = self._metres(lat, lon)
        self.x0, self.y1 = x.min(), y.max()                     # left and north edge
        extent = np.ptp(x), np.ptp(y)
        k = min(BOX[0] / max(extent[0], 1), BOX[1] / max(extent[1], 1))
        self.k, self.s = k * scale, scale                       # pixels per metre
        self.size = tuple(2 * int(np.ceil((e * k + 2 * PAD) * scale / 2)) for e in extent)
        self.base = self._artwork(x, y, np.concatenate([r[2] for r in runs]),
                                  np.cumsum([len(r[0]) for r in runs])[:-1])
        self.dot = disc(DOT_R * scale, (255, 255, 255, 255), 6 * scale)
        self.blank = self.base.tobytes()

    @classmethod
    def from_telemetry(cls, telemetry, scale=1.0):
        """None when there is no usable GPS position."""
        runs = []
        for seg in telemetry.segments:
            lat, lon, v = (seg.data[c] for c in ("lat", "lon", "speed"))
            ok = np.isfinite(lat) & np.isfinite(lon) & (v > MOVING_KMH)
            if ok.any():
                runs.append((lat[ok], lon[ok], v[ok]))
        if not runs:
            return None
        lat, lon = (np.concatenate([r[i] for r in runs]) for i in (0, 1))
        if max(np.ptp(lat), np.ptp(lon) * np.cos(np.radians(lat[0]))) * 111_000 < MIN_EXTENT_M:
            return None
        return cls(scale, runs)

    def _metres(self, lat, lon):
        return (lon - self.lon0) * self.m_per_lon, (lat - self.lat0) * 111_320

    def _pixels(self, x, y):
        return PAD * self.s + (x - self.x0) * self.k, PAD * self.s + (self.y1 - y) * self.k

    def _artwork(self, x, y, speed, breaks):
        mean = _local_mean(x, y, speed)
        lo, hi = np.percentile(mean, [2, 98])
        f = np.clip((mean - lo) / max(hi - lo, 1), 0, 1)
        pos, cols = zip(*SPEED_STOPS)
        rgb = np.column_stack([np.interp(f, pos, [c[i] for c in cols]) for i in range(3)])
        colours = [tuple(c) + (255,) for c in rgb.astype(int).tolist()]

        joined = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])) <= MAX_STEP_M
        joined[0] = False
        joined[breaks] = False

        img = Image.new("RGBA", (self.size[0] * SS, self.size[1] * SS), PANEL[:3] + (0,))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], 44 * self.s * SS, fill=PANEL)
        px, py = self._pixels(x, y)
        pts = list(zip((px * SS).tolist(), (py * SS).tolist()))
        for width, edge in ((EDGE, True), (LINE, False)):
            w = max(1.0, width * self.s * SS)
            for i, (cx, cy) in enumerate(pts):
                c = (10, 12, 15, 235) if edge else colours[i]
                if joined[i]:
                    d.line([pts[i - 1], (cx, cy)], fill=c, width=round(w))
                d.ellipse([cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2], fill=c)
        return np.asarray(img.resize(self.size, Image.LANCZOS)).copy()

    def position(self, lat, lon):
        """Panel pixel of a GPS position, kept inside the panel."""
        px, py = self._pixels(*self._metres(lat, lon))
        m = DOT_R * self.s + 4
        return (float(np.clip(px, m, self.size[0] - m)), float(np.clip(py, m, self.size[1] - m)))

    def render(self, lat, lon):
        """RGBA bytes for one frame; without a position just the map."""
        if np.isnan(lat) or np.isnan(lon):
            return self.blank
        img = Image.fromarray(self.base)
        x, y = self.position(lat, lon)
        img.alpha_composite(self.dot, (round(x - self.dot.width / 2),
                                       round(y - self.dot.height / 2)))
        return img.tobytes()
