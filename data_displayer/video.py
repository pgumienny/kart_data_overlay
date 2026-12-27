"""Read video properties and render the gauges onto a video with ffmpeg."""

import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from .hud import H, W, Hud
from .laptimer import LapTimer
from .sync import require_local
from .trackmap import TrackMap

RESERVE_BYTES = 1_000_000_000       # always leave this much disk space free
DIGIT_HZ = 10                       # refresh rate of the numbers
UNITS = {"kmh": ("km/h", 1.0), "mph": ("mph", 1 / 1.609344)}
POSITIONS = ("bottom-right", "bottom-left", "bottom-center",
             "top-right", "top-left", "top-center")


class VideoError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    duration: float
    bitrate: int
    pix_fmt: str
    full_range: bool
    matrix: str
    frames: int = 0             # 0 = not stated in the file


@dataclass
class Style:
    position: str = "bottom-right"
    map_position: str | None = None     # None = top-right if free; or "none"
    timer_position: str | None = None   # None = top-left if free; or "none"
    best: str = "so-far"                # or "session"
    scale: float = 1.0
    units: str = "kmh"
    max_speed: float | None = None      # in display units; None = fit the data
    max_rpm: float | None = None
    max_g: float | None = None
    font: str | None = None


@dataclass
class Encoding:
    codec: str = "hevc"
    bitrate: int | None = None          # bit/s; None = same as the source
    height: int | None = None           # None = same as the source
    overlay_fps: float = 30.0


def _tool(name):
    path = shutil.which(name)
    if not path:
        raise VideoError(f"{name} not found - install ffmpeg")
    return path


def probe(path):
    require_local(path)
    cmd = [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_streams",
           "-show_format", "-of", "json", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise VideoError(f"cannot read {Path(path).name}: {p.stderr.strip()}")
    info = json.loads(p.stdout)
    if not info.get("streams"):
        raise VideoError(f"{Path(path).name}: no video stream")
    v, fmt = info["streams"][0], info["format"]
    w, h = v["width"], v["height"]
    rot = next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d), 0)
    if abs(int(rot)) % 180 == 90:           # ffmpeg rotates such videos upright
        w, h = h, w
    duration = float(v.get("duration") or fmt.get("duration") or 0)
    if duration <= 0:
        raise VideoError(f"{Path(path).name}: unknown duration")
    fps = Fraction(v["avg_frame_rate"] if v.get("avg_frame_rate", "0/0") != "0/0"
                   else v["r_frame_rate"])
    pix = v.get("pix_fmt", "yuv420p")
    space = v.get("color_space", "")
    matrix = "bt2020" if space.startswith("bt2020") else \
        "bt601" if space in ("smpte170m", "bt470bg") or (not space and h < 720) else "bt709"
    return VideoInfo(w, h, fps, duration, int(v.get("bit_rate") or fmt.get("bit_rate") or 0),
                     pix, v.get("color_range") == "pc" or pix.startswith("yuvj"), matrix,
                     int(v.get("nb_frames") or 0))


@lru_cache(maxsize=None)
def pick_encoder(codec):
    out = subprocess.run([_tool("ffmpeg"), "-hide_banner", "-encoders"],
                         capture_output=True, text=True).stdout
    have = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1}
    hw = [f"{codec}_videotoolbox"] if platform.system() == "Darwin" else []
    for enc in hw + [{"hevc": "libx265", "h264": "libx264"}[codec]]:
        if enc in have:
            return enc
    raise VideoError(f"this ffmpeg has no {codec} encoder")


def output_bitrate(info, enc):
    if enc.bitrate:
        return enc.bitrate
    rate = info.bitrate or 50_000_000
    if enc.height and enc.height < info.height:
        rate = rate * (enc.height / info.height) ** 1.5
    return int(max(rate, 2_000_000))


def estimate_size(info, enc, duration=None):
    return int(output_bitrate(info, enc) / 8 * (duration or info.duration) * 1.05)


def make_hud(telemetry, video_height, style):
    unit, k = UNITS[style.units]
    speed, rpm, g = telemetry.scale_limits(k)
    return Hud(video_height / 2160 * style.scale, style.max_speed or speed,
               style.max_rpm or rpm, style.max_g or g, unit, style.font)


class Overlay:
    """The panels and where they go. ffmpeg gets them as one picture, the "sheet",
    with the panels stacked, and cuts them apart again."""

    def __init__(self, telemetry, info, enc, style):
        fw, fh = _frame_size(info, enc)
        scale = fh / 2160 * style.scale
        self.telemetry, self.units = telemetry, style.units
        self.hud = make_hud(telemetry, fh, style)
        where = _corners(style)
        self.map = self.timer = None
        if where["map"] != "none":
            self.map = TrackMap.from_telemetry(telemetry, scale)
        if where["timer"] != "none":
            self.timer = LapTimer.from_telemetry(telemetry, scale, style.font,
                                                 style.best == "session")
        panels = [(name, p) for name, p in
                  (("gauges", self.hud), ("map", self.map), ("timer", self.timer)) if p]
        self.places = [(*_placement(p.size, fw, fh, where[name]), *p.size) for name, p in panels]
        for i, (x, y, w, h) in enumerate(self.places):
            for j, (x2, y2, w2, h2) in enumerate(self.places[:i]):
                if x < x2 + w2 and x2 < x + w and y < y2 + h2 and y2 < y + h:
                    raise VideoError(f"the {panels[j][0]} and the {panels[i][0]} overlap; change "
                                     "their positions or --scale")
        self.sheet = max(p[2] for p in self.places), sum(p[3] for p in self.places)

    def frames(self, times):
        """Yield the sheet (RGBA bytes) for each video time."""
        streams = [hud_frames(self.hud, self.telemetry, times, self.units)]
        if self.map:
            pos = self.telemetry.sample(times)
            streams.append(self.map.render(*p) for p in zip(pos["lat"], pos["lon"]))
        if self.timer:
            streams.append(self.timer.render(t) for t in times)
        sheet = np.zeros((self.sheet[1], self.sheet[0], 4), np.uint8)
        for pictures in zip(*streams):
            top = 0
            for picture, (_, _, w, h) in zip(pictures, self.places):
                sheet[top:top + h, :w] = np.frombuffer(picture, np.uint8).reshape(h, w, 4)
                top += h
            yield sheet.tobytes()


def _corners(style):
    """Position of each panel; those not chosen by the user take a free corner."""
    where = {"gauges": style.position, "map": style.map_position, "timer": style.timer_position}
    for name, corners in (("map", ("top-right", "top-left")),
                          ("timer", ("top-left", "bottom-left", "top-right"))):
        if not where[name]:
            where[name] = next((c for c in corners if c not in where.values()), corners[-1])
    return where


def hud_frames(hud, telemetry, times, units="kmh"):
    """Yield the gauge panel (RGBA bytes) for each video time."""
    k = UNITS[units][1]

    def values(t):
        d = telemetry.sample(t)
        return np.column_stack([d["speed"] * k, d["rpm"], d["g_lat"], d["g_lon"]])

    now = values(times)
    # the numbers show the middle of each step, so they are neither early nor late
    shown = values((np.floor(np.asarray(times) * DIGIT_HZ + 1e-6) + 0.5) / DIGIT_HZ)
    for a, b in zip(now, shown):
        yield hud.render(*a, shown=b)


def _placement(size, frame_w, frame_h, position):
    w, h = size
    margin = round(frame_h / 2160 * 60)
    if w + 2 * margin > frame_w or h + 2 * margin > frame_h:
        raise VideoError("the gauges don't fit on this video; use a smaller --scale")
    vert, horiz = position.split("-")
    x = {"left": margin, "center": (frame_w - w) // 2, "right": frame_w - w - margin}[horiz]
    y = margin if vert == "top" else frame_h - h - margin
    return x // 2 * 2, y // 2 * 2


def _filter(info, enc, places):
    rng = "full" if info.full_range else "limited"
    ten = "10" in info.pix_fmt
    n = len(places)
    parts = [f"[1:v]scale=out_color_matrix={info.matrix}:out_range={rng},"
             f"format={'yuva420p10le' if ten else 'yuva420p'},"
             f"split={n}" + "".join(f"[s{i}]" for i in range(n))]
    video, top = "0:v", 0
    if enc.height:
        parts.append(f"[0:v]scale=-2:{enc.height}[m]")
        video = "m"
    for i, (x, y, w, h) in enumerate(places):
        out = "v" if i == n - 1 else f"v{i}"
        parts.append(f"[s{i}]crop={w}:{h}:0:{top}[p{i}]")
        parts.append(f"[{video}][p{i}]overlay=x={x}:y={y}:eof_action=repeat:"
                     f"format={'yuv420p10' if ten else 'yuv420'}[{out}]")
        video, top = out, top + h
    return ";".join(parts)


def _frame_size(info, enc):
    if not enc.height:
        return info.width, info.height
    return round(info.width * enc.height / info.height / 2) * 2, enc.height


def render(video, output, telemetry, style=Style(), enc=Encoding(), start=0.0,
           duration=None, overwrite=False, progress=True):
    """Write `output`: the video with gauges on top, original audio untouched."""
    video, output = Path(video), Path(output)
    if output.exists() and output.resolve() == video.resolve():
        raise VideoError("output would replace the source video")
    if output.exists() and not overwrite:
        raise VideoError(f"{output.name} already exists (use --overwrite)")
    info = probe(video)
    if not 0 <= start < info.duration:
        raise VideoError(f"--start is outside the video ({info.duration:.1f} s long)")
    length = min(duration or math.inf, info.duration - start)

    need = estimate_size(info, enc, length)
    free = shutil.disk_usage(output.parent).free
    if need + RESERVE_BYTES > free:
        raise VideoError(f"not enough disk space: needs about {need / 1e9:.1f} GB, "
                         f"{free / 1e9:.1f} GB free")

    overlay = Overlay(telemetry, info, enc, style)
    # The gauges run at the video's rate divided by a whole number, so their updates
    # fall exactly on video frames.
    ofps = info.fps / max(1, math.ceil(info.fps / Fraction(enc.overlay_fps) - Fraction(1, 50)))
    times = start + np.arange(math.ceil(length * ofps) + 1) / float(ofps)

    encoder = pick_encoder(enc.codec)
    clip = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{length:.3f}"] if duration else [])
    part = output.with_name(f"{output.stem}.part{output.suffix}")
    cmd = [_tool("ffmpeg"), "-hide_banner", "-v", "error", "-nostdin", "-y",
           *clip, "-i", str(video),
           "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "{}x{}".format(*overlay.sheet),
           "-framerate", str(ofps), "-i", "pipe:0",
           "-filter_complex", _filter(info, enc, overlay.places),
           "-map", "[v]", "-map", "0:a?", "-c:a", "copy", "-map_metadata", "0",
           "-c:v", encoder, "-b:v", str(output_bitrate(info, enc)),
           *(["-tag:v", "hvc1"] if enc.codec == "hevc" else []),
           "-t", f"{length:.3f}", str(part)]

    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            meter = Progress(length, progress)
            try:
                for t, frame in zip(times, overlay.frames(times)):
                    proc.stdin.write(frame)
                    meter.update(t - start)
                proc.stdin.close()
            except BrokenPipeError:
                pass                       # ffmpeg stopped early; its exit code decides
            code = proc.wait()
            errors.seek(0)
            message = errors.read().decode(errors="replace").strip()
            if code:
                raise VideoError(f"ffmpeg failed: {message[-1500:] or f'exit code {code}'}")
            got = probe(part)
            if abs(got.duration - length) > 1.0:
                raise VideoError(f"output is {got.duration:.1f} s long, expected {length:.1f} s. "
                                 f"{message}")
            part.replace(output)
            meter.finish()
            missing = round(length * info.fps) - got.frames
            if got.frames and missing > 2:
                print(f"  WARNING: the encoder dropped {missing} frames, so the video skips "
                      "briefly somewhere. Rendering it again usually fixes that.")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            part.unlink(missing_ok=True)
    return output


def preview(video, output, telemetry, at, style=Style(), height=None):
    """Write a single frame with gauges as an image."""
    info = probe(video)
    if not 0 <= at < info.duration:
        raise VideoError(f"--at is outside the video ({info.duration:.1f} s long)")
    enc = Encoding(height=height)
    overlay = Overlay(telemetry, info, enc, style)
    frame = next(overlay.frames(np.array([at])))
    cmd = [_tool("ffmpeg"), "-hide_banner", "-v", "error", "-y", "-ss", f"{at:.3f}",
           "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", "{}x{}".format(*overlay.sheet), "-i", "pipe:0",
           "-filter_complex", _filter(info, enc, overlay.places),
           "-map", "[v]", "-frames:v", "1", "-update", "1", str(output)]
    p = subprocess.run(cmd, input=frame, capture_output=True)
    if p.returncode:
        raise VideoError(f"ffmpeg failed: {p.stderr.decode(errors='replace').strip()[-1500:]}")
    return Path(output)


class Progress:
    """A live line on a terminal, a line per 10 % otherwise."""

    def __init__(self, total, enabled=True):
        self.total, self.enabled = total, enabled
        self.t0 = self.last = time.monotonic()
        self.tty = sys.stdout.isatty()
        self.tenth = 0

    def update(self, done):
        now = time.monotonic()
        if not self.enabled or now - self.last < 0.5:
            return
        self.last = now
        f = min(done / self.total, 1.0)
        spent = now - self.t0
        left = spent * (1 - f) / f if f > 0 else 0
        line = f"  {f:4.0%}  {done / spent:.2f}x real time, {left / 60:.1f} min left"
        if self.tty:
            print(f"\r{line}   ", end="", flush=True)
        elif int(f * 10) > self.tenth:
            self.tenth = int(f * 10)
            print(line, flush=True)

    def finish(self):
        if self.enabled:
            spent = time.monotonic() - self.t0
            print(("\r" if self.tty else "") + f"  done in {spent / 60:.1f} min" + " " * 30,
                  flush=True)
