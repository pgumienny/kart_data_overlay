"""Draw the lap timer: lap number, running time, live delta, last lap and best lap."""

import numpy as np
from PIL import Image, ImageDraw

from .delta import delta_curve
from .hud import DIM, INK, LINE, PANEL, SS, Digits, load_font

W, H = 480, 472
LEFT, RIGHT = 40, 440
Y_LAP, Y_TIME, Y_LINE, Y_DELTA, Y_LAST, Y_BEST = 66, 172, 244, 296, 360, 422
BEST = (205, 160, 255, 255)
FASTER, SLOWER = (92, 226, 118, 255), (255, 104, 88, 255)
DELTA_HZ = 10


def lap_text(seconds, decimals=3):
    """46.213 or 1:07.389; '--.---' when there is none yet."""
    if seconds is None:
        return "--." + "-" * decimals
    units = round(seconds * 10 ** decimals)
    minutes, rest = divmod(units, 60 * 10 ** decimals)
    rest = f"{rest / 10 ** decimals:0{3 + decimals if minutes else 0}.{decimals}f}"
    return f"{minutes}:{rest}" if minutes else rest


def clock_text(seconds):
    """0:32.4, cut off rather than rounded, like a stopwatch."""
    if seconds is None:
        return "-:--.-"
    minutes, tenths = divmod(int(seconds * 10 + 1e-6), 600)
    return f"{minutes}:{tenths // 10:02d}.{tenths % 10}"


def delta_text(seconds):
    """-0.34 (faster) or +0.12"""
    if seconds is None or not np.isfinite(seconds):
        return "-.--"
    return f"{np.clip(round(seconds, 2), -99.99, 99.99) + 0.0:+.2f}"


class LapTimer:
    def __init__(self, scale, sessions, font=None, whole_session=False):
        """whole_session: "best" is the final best lap from the start, instead of the best
        lap so far."""
        self.whole_session = whole_session
        self._curves = {}
        self.s, self.font = scale, font
        self.sessions = sorted(sessions, key=lambda x: x.start)
        self.size = tuple(2 * round(d * scale / 2) for d in (W, H))
        self.base = {out: self._artwork(out) for out in (False, True)}
        self.d_lap = Digits(84 * scale, INK, font)
        self.d_time = Digits(128 * scale, INK, font)
        self.d_last = Digits(62 * scale, INK, font)
        self.d_best = Digits(62 * scale, BEST, font)
        self.d_delta = {c: Digits(62 * scale, c, font) for c in (INK, FASTER, SLOWER)}
        self._cache = None, None

    @classmethod
    def from_telemetry(cls, telemetry, scale=1.0, font=None, whole_session=False):
        """None when no start/finish crossing was recorded."""
        sessions = telemetry.lap_sessions()
        return cls(scale, sessions, font, whole_session) if sessions else None

    def _artwork(self, out_lap):
        k = self.s * SS
        img = Image.new("RGBA", (self.size[0] * SS, self.size[1] * SS), PANEL[:3] + (0,))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], 44 * k, fill=PANEL)
        for y, s in ((Y_LAP, "OUT LAP" if out_lap else "LAP"), (Y_DELTA, "DELTA"),
                     (Y_LAST, "LAST"), (Y_BEST, "BEST")):
            d.text((LEFT * k, y * k), s, font=load_font(46 * k, self.font), fill=DIM, anchor="lm")
        d.line([LEFT * k, Y_LINE * k, RIGHT * k, Y_LINE * k], fill=LINE, width=max(1, round(3 * k)))
        return img.resize(self.size, Image.LANCZOS)

    def delta(self, laps, t):
        """Time lost (+) or gained (-) against the best lap at the kart's place on the track."""
        lap, best = laps.current(t), laps.best_lap(t, self.whole_session)
        if not lap or not best or laps.trace is None:
            return None
        key = lap[0], best[0]
        if key not in self._curves:
            self._curves[key] = delta_curve(laps.trace, lap, best)
        curve = self._curves[key]
        if curve is None:
            return None
        t = np.clip((np.floor(t * DELTA_HZ + 1e-6) + 0.5) / DELTA_HZ, *lap)
        return float(np.interp(t, *curve))

    def texts(self, t):
        """(lap number, clock, delta, last, best) as shown at video time t; number '' = out-lap."""
        # the session running at t, else the one before it (its times stay on screen)
        begun = [s for s in self.sessions if s.start <= t]
        if not begun:
            return "--", clock_text(None), delta_text(None), lap_text(None), lap_text(None)
        laps = begun[-1]
        n, running, last, best = laps.state(t)
        if self.whole_session:
            best = laps.best
        return ("--" if n is None else "" if n == 1 else str(n), clock_text(running),
                delta_text(self.delta(laps, t)), lap_text(last, laps.decimals), lap_text(best, laps.decimals))

    def render(self, t):
        """RGBA bytes for one frame."""
        texts = self.texts(t)
        if texts != self._cache[0]:
            s = self.s
            img = self.base[texts[0] == ""].copy()
            d = texts[2]
            colour = INK if d in ("-.--", "+0.00") else FASTER if d[0] == "-" else SLOWER
            for digits, text, y in zip((self.d_lap, self.d_time, self.d_delta[colour], self.d_last,
                                        self.d_best), texts,
                                       (Y_LAP, Y_TIME, Y_DELTA, Y_LAST, Y_BEST)):
                digits.draw(img, text, RIGHT * s, y * s)
            self._cache = texts, img.tobytes()
        return self._cache[1]
