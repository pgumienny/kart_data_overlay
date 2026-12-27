"""Draw the gauge panel: RPM bar, g-force circle and speed dial.

Everything static is drawn once, at 2x and scaled down for smooth edges, in an "off"
and an "on" version. A frame is then the "off" picture with the lit part of each gauge
blended in from the "on" picture, plus digits and the g dot. That takes about a
millisecond, which matters at tens of thousands of frames per video.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1000, 660                   # panel size in design units (= pixels at 2160p)
SS = 2                             # supersampling of static artwork

PANEL = (12, 14, 18, 165)
INK = (255, 255, 255, 255)
DIM = (190, 196, 204, 255)
OFF = (62, 66, 73, 190)            # drawing replaces the panel, so no low alpha here
LINE = (128, 133, 140, 210)
SPEED = (64, 196, 255, 255)
DOT = (255, 159, 28, 255)
RPM_STOPS = [(0.0, (38, 198, 160)), (0.62, (120, 214, 70)),
             (0.82, (255, 200, 40)), (1.0, (255, 62, 48))]

BAR = (40, 126, 960, 176)          # RPM bar
SEGMENTS = 46
G_C, G_R = (230, 410), 160         # g circle
S_C, S_R, S_W = (715, 440), 215, 34   # speed dial
A0, A1 = 150.0, 390.0              # dial sweep, degrees clockwise from 3 o'clock

FONTS = ["/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "C:/Windows/Fonts/arialbd.ttf"]


def load_font(size, path=None):
    size = max(6, round(size))
    if path:
        return ImageFont.truetype(str(path), size)
    for p in FONTS:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _rpm_colour(f):
    pos, cols = zip(*RPM_STOPS)
    return tuple(int(np.interp(f, pos, [c[i] for c in cols])) for i in range(3)) + (255,)


def disc(r, colour, outline):
    """A smooth filled circle with a dark outline, as a small picture."""
    n = int(np.ceil(r)) * 2 + 4
    im = Image.new("RGBA", (n * 4, n * 4), colour[:3] + (0,))
    c = n * 2
    ImageDraw.Draw(im).ellipse([c - 4 * r, c - 4 * r, c + 4 * r, c + 4 * r], fill=colour,
                               outline=(20, 20, 20, 255), width=max(1, round(4 * outline)))
    return im.resize((n, n), Image.LANCZOS)


class Digits:
    """Pre-drawn characters. Digits share one width so numbers don't jitter."""

    def __init__(self, size, colour, font_path=None):
        font = load_font(size, font_path)
        self.width = max(font.getlength(d) for d in "0123456789")
        top, bottom = font.getbbox("0123456789")[1::2]
        self.height = bottom - top
        self.glyphs = {}
        for ch in "0123456789.:-+":
            adv = self.width if ch not in ".:+" else font.getlength(ch)
            im = Image.new("RGBA", (int(np.ceil(adv)) + 4, self.height + 4), colour[:3] + (0,))
            ImageDraw.Draw(im).text((2 + adv / 2, 2 - top), ch, font=font, fill=colour,
                                    anchor="ma")
            self.glyphs[ch] = (im, adv)

    def draw(self, img, text, x, y, align="right"):
        """x is the right edge or the centre, y the vertical centre of the digits."""
        total = sum(self.glyphs[c][1] for c in text)
        x -= total if align == "right" else total / 2
        for c in text:
            im, adv = self.glyphs[c]
            img.alpha_composite(im, (round(x) - 2, round(y - self.height / 2) - 2))
            x += adv


class Hud:
    def __init__(self, scale=1.0, max_speed=80, max_rpm=6500, max_g=1.5,
                 speed_unit="km/h", font=None):
        self.s = scale
        self.max_speed, self.max_rpm, self.max_g = max_speed, max_rpm, max_g
        self.unit, self.font = speed_unit, font
        self.size = tuple(2 * round(d * scale / 2) for d in (W, H))   # even, for 4:2:0

        self.off = self._artwork(lit=False)
        self.on = self._artwork(lit=True)

        # dial pixels, with their position along the sweep in degrees
        w, h = self.size
        yy, xx = np.mgrid[0:h, 0:w]
        dx, dy = (xx + .5) / scale - S_C[0], (yy + .5) / scale - S_C[1]
        r = np.hypot(dx, dy)
        ang = (np.degrees(np.arctan2(dy, dx)) - A0) % 360
        ang = np.where(ang > (360 + A1 - A0) / 2, ang - 360, ang)
        self.dial = np.nonzero((r > S_R - S_W - 2) & (r < S_R + 2) & (ang < A1 - A0 + 3))
        self.dial_ang = ang[self.dial]
        self.dial_aa = np.radians(1) * r[self.dial] * scale        # px per degree
        self.dial_off = self.off[self.dial].astype(np.float32)
        self.dial_delta = self.on[self.dial].astype(np.float32) - self.dial_off

        self.d_speed = Digits(150 * scale, INK, font)
        self.d_rpm = Digits(84 * scale, INK, font)
        self.d_g = Digits(64 * scale, INK, font)
        self.dot = disc(26 * scale, DOT, 3 * scale)
        self.blank = self._frame_without_data()

    # -- static artwork ------------------------------------------------------ #
    def _artwork(self, lit):
        k = self.s * SS
        img = Image.new("RGBA", (self.size[0] * SS, self.size[1] * SS), PANEL[:3] + (0,))
        d = ImageDraw.Draw(img)
        px = lambda *v: [x * k for x in v]
        lw = lambda x: max(1, round(x * k))

        def text(x, y, s, size, colour, anchor="mm"):
            d.text((x * k, y * k), s, font=load_font(size * k, self.font), fill=colour,
                   anchor=anchor)

        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], 44 * k, fill=PANEL)

        # RPM bar
        text(BAR[0], 74, "RPM", 46, DIM, "lm")
        step = (BAR[2] - BAR[0]) / SEGMENTS
        for i in range(SEGMENTS):
            x = BAR[0] + i * step
            d.rectangle(px(x, BAR[1], x + step - 5, BAR[3]),
                        fill=_rpm_colour((i + .5) / SEGMENTS) if lit else OFF)
        for r in range(0, int(self.max_rpm) + 1, 1000):
            x = BAR[0] + (BAR[2] - BAR[0]) * r / self.max_rpm
            text(min(max(x, BAR[0] + 8), BAR[2] - 8), 202, str(r // 1000), 30, DIM)

        # g circle: rings every 0.5 g
        n = max(1, round(self.max_g / 0.5))
        for i in range(1, n + 1):
            r = G_R * i / n
            d.ellipse(px(G_C[0] - r, G_C[1] - r, G_C[0] + r, G_C[1] + r),
                      outline=DIM if i == n else LINE,
                      width=lw(5 if i == n else 3))
        for a, b in (((-1, 0), (1, 0)), ((0, -1), (0, 1))):
            d.line(px(G_C[0] + a[0] * G_R, G_C[1] + a[1] * G_R,
                      G_C[0] + b[0] * G_R, G_C[1] + b[1] * G_R),
                   fill=LINE, width=lw(3))
        text(G_C[0] + 62, 612, "g", 46, DIM, "lm")

        # speed dial
        d.arc(px(S_C[0] - S_R, S_C[1] - S_R, S_C[0] + S_R, S_C[1] + S_R), A0, A1,
              fill=SPEED if lit else OFF, width=lw(S_W))
        step = 10 if self.max_speed <= 100 else 20
        for v in range(0, int(self.max_speed) + 1, step):
            a = np.radians(A0 + (A1 - A0) * v / self.max_speed)
            r = S_R - S_W - 28
            text(S_C[0] + r * np.cos(a), S_C[1] + r * np.sin(a), str(v), 28, DIM)
        text(S_C[0], S_C[1] + 100, self.unit, 42, DIM)
        return np.asarray(img.resize(self.size, Image.LANCZOS)).copy()

    def _numbers(self, img, speed, rpm, g):
        s = self.s
        self.d_rpm.draw(img, rpm, BAR[2] * s, 74 * s)
        self.d_speed.draw(img, speed, S_C[0] * s, (S_C[1] + 5) * s, "centre")
        self.d_g.draw(img, g, (G_C[0] + 48) * s, 612 * s)

    def _frame_without_data(self):
        img = Image.fromarray(self.off)
        self._numbers(img, "--", "----", "-.-")
        return img.tobytes()

    # -- per frame ------------------------------------------------------------ #
    def render(self, speed, rpm, g_lat, g_lon, shown=None):
        """RGBA bytes for one frame. Speed in display units, g_lat > 0 turning right,
        g_lon > 0 accelerating. `shown` = (speed, rpm, g_lat, g_lon) for the digits,
        which may be refreshed less often than the gauges to stay readable."""
        if np.isnan([speed, rpm, g_lat, g_lon]).any():
            return self.blank
        s = self.s
        a = self.off.copy()

        f = np.clip(speed / self.max_speed, 0, 1) * (A1 - A0)
        lit = np.clip((f - self.dial_ang) * self.dial_aa + 0.5, 0, 1) if f > 0 \
            else np.zeros_like(self.dial_ang)
        a[self.dial] = self.dial_off + self.dial_delta * lit[:, None]

        x0, y0, x1, y1 = (round(v * s) for v in BAR)
        x = round((BAR[0] + (BAR[2] - BAR[0]) * np.clip(rpm / self.max_rpm, 0, 1)) * s)
        a[y0 - 1:y1 + 1, x0 - 1:x] = self.on[y0 - 1:y1 + 1, x0 - 1:x]

        img = Image.fromarray(a)
        # The dot shows the force the driver feels: right in a left turn, up on braking.
        gx, gy = -g_lat / self.max_g, g_lon / self.max_g
        over = max(1.0, float(np.hypot(gx, gy)))
        cx, cy = (G_C[0] + G_R * gx / over) * s, (G_C[1] + G_R * gy / over) * s
        img.alpha_composite(self.dot, (round(cx - self.dot.width / 2),
                                       round(cy - self.dot.height / 2)))
        v, r, la, lo = shown if shown is not None and not np.isnan(shown).any() \
            else (speed, rpm, g_lat, g_lon)
        self._numbers(img, f"{v:.0f}", f"{round(r, -1):.0f}", f"{np.hypot(la, lo):.1f}")
        return img.tobytes()
