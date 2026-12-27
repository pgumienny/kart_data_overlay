"""Command line interface."""

import argparse
import shutil
import signal
import sys
from pathlib import Path

from . import __doc__ as ABOUT
from .bestlap import best_clips
from .laptimer import clock_text, lap_text
from .sync import SyncError, list_videos, telemetry_for
from .telemetry import Telemetry, TelemetryError, load_csv
from .video import (POSITIONS, UNITS, Encoding, Style, VideoError, estimate_size, preview,
                    probe, render)

ERRORS = (SyncError, TelemetryError, VideoError, OSError)


def seconds(text):
    """'95.5', '1:35.5' or '0:01:35.5' -> seconds"""
    try:
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a time: {text!r}") from None


def bitrate(text):
    """'50M' -> 50000000"""
    try:
        k = {"k": 1e3, "m": 1e6}.get(text[-1:].lower())
        value = int(float(text[:-1]) * k) if k else int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError(f"not a bitrate: {text!r}")
    return value


def positive(text):
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be a number above 0: {text!r}")
    return value


def even(text):
    value = int(positive(text))
    return max(2, value // 2 * 2)


def build_parser():
    look = argparse.ArgumentParser(add_help=False)
    g = look.add_argument_group("gauges")
    g.add_argument("--position", choices=POSITIONS, default="bottom-right")
    g.add_argument("--map-position", choices=(*POSITIONS, "none"),
                   help="where the track map goes, or none (default: top-right)")
    g.add_argument("--timer-position", choices=(*POSITIONS, "none"),
                   help="where the lap timer goes, or none (default: top-left)")
    g.add_argument("--best", choices=("so-far", "session"), default="so-far",
                   help="best lap shown and used for the delta: the best so far at that moment "
                        "(default), or the final best of the session")
    g.add_argument("--scale", type=positive, default=1.0, help="size of all panels (default 1)")
    g.add_argument("--units", choices=UNITS, default="kmh")
    g.add_argument("--max-speed", type=positive, help="end of the speed dial (default: fit the data)")
    g.add_argument("--max-rpm", type=positive, help="end of the RPM bar (default: fit the data)")
    g.add_argument("--max-g", type=positive, help="edge of the g circle (default: fit the data)")
    g.add_argument("--font", help="TrueType font file")
    g.add_argument("--height", type=even, metavar="PIXELS",
                   help="scale the picture, e.g. 1080 (default: same as the source)")
    g = look.add_argument_group("synchronisation")
    g.add_argument("--telemetry", metavar="DIR", type=Path,
                   help="logger CSV files (default: telemetry/ next to the video, "
                        "else the video's folder)")
    g.add_argument("--sync-dir", metavar="DIR", help="where kart_video_sync is")
    g.add_argument("--resync", action="store_true",
                   help="match again even if a synced CSV exists")

    out = argparse.ArgumentParser(add_help=False)
    g = out.add_argument_group("output")
    g.add_argument("--codec", choices=("hevc", "h264"), default="hevc")
    g.add_argument("--bitrate", type=bitrate, help="e.g. 50M (default: same as the source)")
    g.add_argument("--overlay-fps", type=positive, default=30.0,
                   help="highest refresh rate of the gauges (default 30)")
    g.add_argument("--overwrite", action="store_true", help="replace existing output files")

    one = argparse.ArgumentParser(add_help=False)
    one.add_argument("video", type=Path)
    one.add_argument("-o", "--output", type=Path)
    one.add_argument("--csv", type=Path, help="use this CSV instead of searching for one")
    one.add_argument("--offset", type=seconds, metavar="TIME",
                     help="with --csv: point in the video where the logger starts")

    ap = argparse.ArgumentParser(prog="data-displayer", description=ABOUT)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("render", parents=[one, out, look], help="overlay data on one video")
    p.add_argument("--start", type=seconds, default=0.0, metavar="TIME", help="start here, e.g. 5:00")
    p.add_argument("--duration", type=positive, metavar="SECONDS", help="render only this long")
    p.set_defaults(func=cmd_render)
    p = sub.add_parser("preview", parents=[one, look], help="save one frame as an image")
    p.add_argument("--at", type=seconds, required=True, metavar="TIME", help="e.g. 5:00")
    p.set_defaults(func=cmd_preview)
    p = sub.add_parser("batch", parents=[out, look],
                       help="overlay data on every video in a folder that has telemetry")
    p.add_argument("folder", type=Path)
    p.add_argument("--output-dir", type=Path, help="default: next to the videos")
    p.add_argument("--dry-run", action="store_true",
                   help="show what would be done; writes nothing")
    p.set_defaults(func=cmd_batch)
    p = sub.add_parser("best-lap", parents=[out, look],
                       help="render the fastest lap of each session as a separate clip",
                       description="Render the fastest lap of each logger session as a clip, from "
                       "the middle of the last corner before the lap to the beginning of the first "
                       "corner after it.")
    p.add_argument("path", type=Path, help="a video, or a folder with videos")
    p.add_argument("--output-dir", type=Path, help="default: next to the videos")
    p.add_argument("--lead-in", type=positive, metavar="SECONDS",
                   help="start this long before the lap instead of at the corner")
    p.add_argument("--lead-out", type=positive, metavar="SECONDS",
                   help="end this long after the lap instead of at the corner")
    p.add_argument("--dry-run", action="store_true", help="only show the laps and cut points")
    p.set_defaults(func=cmd_best_lap)
    return ap


def _style(a):
    return Style(a.position, a.map_position, a.timer_position, a.best, a.scale, a.units, a.max_speed, a.max_rpm, a.max_g, a.font)


def _encoding(a):
    return Encoding(a.codec, a.bitrate, a.height, a.overlay_fps)


def _telemetry(a, video, save=True):
    if getattr(a, "csv", None):
        return Telemetry([load_csv(a.csv, a.offset)])
    if getattr(a, "offset", None) is not None:
        raise TelemetryError("--offset needs --csv")
    return telemetry_for(video, a.telemetry, a.sync_dir, a.resync, save)


def _output(video, folder=None):
    return (folder or video.parent) / f"{video.stem}_overlay.mp4"


def cmd_render(a):
    if not a.video.is_file():
        raise VideoError(f"{a.video}: no such file")
    out = a.output or _output(a.video)
    if out.exists() and not a.overwrite:                # before the slow sync step
        raise VideoError(f"{out.name} already exists (use --overwrite)")
    tel = _telemetry(a, a.video)
    print(f"{a.video.name}: telemetry from {', '.join(s.path.name for s in tel.segments)}")
    render(a.video, out, tel, _style(a), _encoding(a), a.start, a.duration, a.overwrite)
    print(f"  wrote {out}")
    return 0


def cmd_preview(a):
    if not a.video.is_file():
        raise VideoError(f"{a.video}: no such file")
    out = a.output or a.video.with_name(f"{a.video.stem}_preview.jpg")
    print(f"wrote {preview(a.video, out, _telemetry(a, a.video), a.at, _style(a), a.height)}")
    return 0


def cmd_best_lap(a):
    if a.path.is_dir():
        videos = list_videos(a.path)
    elif a.path.is_file():
        videos = [a.path]
    else:
        raise VideoError(f"{a.path}: no such file or folder")
    if a.output_dir and not a.dry_run:
        a.output_dir.mkdir(parents=True, exist_ok=True)
    failed = done = 0
    for v in videos:
        print(v.name)
        try:
            duration = probe(v).duration
            tel = _telemetry(a, v, save=not a.dry_run)
            clips = best_clips(tel, duration, a.lead_in, a.lead_out)
            if not clips:
                raise TelemetryError("no complete timed lap on the video")
        except ERRORS as e:
            print(f"  skipped: {e}")
            continue
        for i, c in enumerate(clips, 1):
            name = f"{v.stem}_best_lap{f'_{i}' if len(clips) > 1 else ''}.mp4"
            out = (a.output_dir or v.parent) / name
            print(f"  lap {c.lap}, {lap_text(c.time, c.decimals)}: {clock_text(c.start)} to "
                  f"{clock_text(c.end)} ({c.lap_start - c.start:.1f} s before, "
                  f"{c.end - c.lap_end:.1f} s after the lap) -> {name}", flush=True)
            if c.faster_off_video:
                print(f"  note: the session's best, {lap_text(c.faster_off_video, c.decimals)}, "
                      "is not completely on the video")
            if a.dry_run:
                continue
            if out.exists() and not a.overwrite:
                print("  skipped: already rendered")
                continue
            try:
                render(v, out, tel, _style(a), _encoding(a), c.start, c.end - c.start, a.overwrite)
                done += 1
            except ERRORS as e:
                failed += 1
                print(f"  FAILED: {e}")
    if not a.dry_run:
        print(f"{done} clip(s) rendered" + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


def cmd_batch(a):
    if not a.folder.is_dir():
        raise VideoError(f"{a.folder}: not a folder")
    videos = list_videos(a.folder)
    if not videos:
        raise VideoError(f"no videos in {a.folder}")
    enc, style = _encoding(a), _style(a)
    if a.output_dir and not a.dry_run:
        a.output_dir.mkdir(parents=True, exist_ok=True)

    # Find all telemetry first: problems show up before hours of rendering.
    print(f"Looking for telemetry for {len(videos)} video(s) in {a.folder}")
    results, jobs, total = {}, [], 0
    for v in videos:
        print(v.name)
        out = _output(v, a.output_dir)
        if out.exists() and not a.overwrite:
            results[v] = "skipped: already rendered"
        else:
            try:
                info = probe(v)
                tel = _telemetry(a, v, save=not a.dry_run)
                cover = tel.coverage(info.duration)
                if not cover:
                    raise TelemetryError("telemetry doesn't cover any of the video")
                size = estimate_size(info, enc)
                total += size
                jobs.append((v, out, tel))
                results[v] = "would render"
                print(f"  {', '.join(s.path.name for s in tel.segments)}: covers {cover:.0%} "
                      f"of {info.duration / 60:.1f} min, output about {size / 1e9:.1f} GB")
                continue
            except ERRORS as e:
                results[v] = f"skipped: {e}"
        print(f"  {results[v]}")

    where = a.output_dir if a.output_dir and a.output_dir.is_dir() else a.folder
    free = shutil.disk_usage(where).free
    print(f"\n{len(jobs)} video(s) to render, about {total / 1e9:.1f} GB; "
          f"{free / 1e9:.1f} GB free on disk")
    if total > free:
        print("WARNING: they won't all fit. Free up space, use --output-dir on another disk, "
              "or lower --bitrate / --height.")

    failed = False
    if not a.dry_run:
        for i, (v, out, tel) in enumerate(jobs, 1):
            print(f"\n[{i}/{len(jobs)}] {v.name} -> {out.name}", flush=True)
            try:
                render(v, out, tel, style, enc, overwrite=a.overwrite)
                results[v] = "done"
            except ERRORS as e:
                failed = True
                results[v] = f"FAILED: {e}"
                print(f"  {results[v]}")

    print("\nSummary")
    for v, r in results.items():
        print(f"  {v.name:<20} {r}")
    return 1 if failed else 0


def _terminate(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    a = build_parser().parse_args(argv)
    # Being terminated cleans up like Ctrl-C: no half-written file, no stray ffmpeg.
    signal.signal(signal.SIGTERM, _terminate)
    try:
        return a.func(a)
    except ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
