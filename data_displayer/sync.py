"""Find the telemetry for a video, using kart_video_sync for the synchronisation.

1. If kart_video_sync has already been run, "<video> - <offset>.csv" sits next to
   the video and is used as is.
2. Otherwise kart_video_sync's own functions match the engine sound to the logger
   files, and the result is saved under that same name, so the slow step runs once.
"""

import os
import re
import shutil
import sys
from functools import lru_cache
from pathlib import Path

from .laps import exact_laps
from .telemetry import Telemetry, load_csv

VIDEO_EXT = {".mp4", ".mov", ".m4v"}
SF_DATALESS = 0x40000000           # macOS: contents not on this disk
ENV_VAR = "KART_VIDEO_SYNC_DIR"
OFFSET_RE = re.compile(r"^(-?)(\d+)m(\d{2})s(\d{3})ms(?: - .*)?$")


class SyncError(RuntimeError):
    pass


def require_local(path):
    """Refuse files that are only in iCloud: opening one silently downloads all of it."""
    if getattr(os.stat(path), "st_flags", 0) & SF_DATALESS:
        raise SyncError(f"{Path(path).name} is only in iCloud; download it in Finder first "
                        f"({os.path.getsize(path) / 1e9:.1f} GB)")


def parse_offset(csv_path, video_stem):
    """Offset in seconds from '<video> - 4m42s870ms.csv', or None for other names."""
    prefix = f"{video_stem} - "
    stem = Path(csv_path).stem
    m = OFFSET_RE.match(stem[len(prefix):]) if stem.startswith(prefix) else None
    if not m:
        return None
    sign, mins, secs, ms = m.groups()
    return (-1 if sign else 1) * (int(mins) * 60 + int(secs) + int(ms) / 1000)


def _csvs(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() == ".csv" and not p.name.startswith("."))


def find_synced(video):
    """[(csv path, offset)] already produced by kart_video_sync for this video."""
    video = Path(video)
    found = [(p, parse_offset(p, video.stem)) for p in _csvs(video.parent)]
    return [(p, off) for p, off in found if off is not None]


def list_videos(folder, suffix="_overlay"):
    """Source videos in a folder, leaving out rendered ones: names ending in `suffix`,
    and '<other video>_something' such as Telemetry Overlay's '<video>_data.MP4'."""
    vids = sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("."))
    stems = {p.stem for p in vids}
    return [p for p in vids
            if not (suffix and p.stem.endswith(suffix))
            and not any(p.stem.startswith(s + "_") for s in stems)]


def raw_telemetry_files(video, telemetry_dir=None):
    """Logger CSVs to match against: `telemetry_dir`, else telemetry/ next to the
    video, else the video's own folder (without already synced copies)."""
    folder = Path(video).parent
    if telemetry_dir:
        return _csvs(telemetry_dir)
    if (folder / "telemetry").is_dir():
        return _csvs(folder / "telemetry")
    stems = [p.stem for p in list_videos(folder)]
    return [p for p in _csvs(folder) if all(parse_offset(p, s) is None for s in stems)]


def find_sync_project(explicit=None):
    here = Path(__file__).resolve().parent.parent
    if explicit or os.environ.get(ENV_VAR):
        places = [Path(explicit or os.environ[ENV_VAR]).expanduser()]
    else:
        places = [here.parent / "kart_video_sync", Path.home() / "kart_sync/kart_video_sync",
                  Path.home() / "kart_video_sync"]
    for p in places:
        if (p / "batch_sync.py").is_file():
            return p
    raise SyncError("kart_video_sync not found (looked in "
                    + ", ".join(map(str, places))
                    + f"). Pass --sync-dir or set {ENV_VAR}.")


@lru_cache(maxsize=None)
def _load_sync_modules(folder):
    sys.path.insert(0, str(folder))
    try:
        import batch_sync
        import kart_sync
        from kart_rpm import HOP_S, analyze
    except ImportError as e:
        raise SyncError(f"cannot import kart_video_sync from {folder}: {e}") from e
    return batch_sync, kart_sync, analyze, HOP_S


@lru_cache(maxsize=64)
def _load_rpm(ks, path, dt):
    _, t, rpm = ks.load_aim_csv(str(path))
    return ks.resample(t, rpm, dt)


def match_video(video, csv_files, sync_dir=None, log=print):
    """Match a video to logger files by engine sound.

    Returns [(csv path, offset s, correlation)]. There is more than one entry when
    the camera kept running over several logger sessions."""
    bs, ks, analyze, dt = _load_sync_modules(find_sync_project(sync_dir))
    log(f"  matching engine sound against {len(csv_files)} telemetry file(s) ...")
    require_local(video)
    res = analyze(str(video), whole=True)
    if res["duration"] < bs.MIN_OVERLAP_S:
        raise SyncError(f"clip too short to match ({res['duration']:.0f} s, "
                        f"needs {bs.MIN_OVERLAP_S} s)")
    tv, rv = res["t"], res["rpm"]

    cands = []
    for p in csv_files:
        try:
            tt, rt = _load_rpm(ks, p, dt)
        except (ValueError, IndexError) as e:
            log(f"  skipping {p.name}: {e}")
            continue
        off, r, _ = ks.coarse_match(tv, rv, tt, rt, dt, bs.MIN_OVERLAP_S)
        cands.append(dict(path=p, tt=tt, rt=rt, offset=off, r=r))
    cands.sort(key=lambda c: -c["r"])

    good = []
    for c in cands[:bs.TOP_K]:
        v = bs.verify(tv, rv, c)
        if v and v["ok"]:
            good.append({**c, **v})
    good.sort(key=lambda c: -c["full_r"])

    # Keep the best file, then any others that fill a different part of the video.
    chosen = []
    for c in good:
        lo, hi = c["offset"] + c["tt"][0], c["offset"] + c["tt"][-1]
        if all(hi <= a or lo >= b for a, b, _ in chosen):
            chosen.append((lo, hi, c))
        elif c["full_r"] > chosen[0][2]["full_r"] - bs.AMBIGUOUS_GAP:
            log(f"  WARNING: {c['path'].name} fits almost as well as "
                f"{chosen[0][2]['path'].name} - check the result")
    return [(c["path"], c["offset"], c["full_r"])
            for _, _, c in sorted(chosen, key=lambda x: x[0])]


def save_synced(video, csv_path, offset, sync_dir=None):
    """Save a match under kart_video_sync's naming scheme; never replaces a file."""
    folder = find_sync_project(sync_dir)
    _, ks, _, _ = _load_sync_modules(folder)
    video = Path(video)
    out = video.with_name(f"{video.stem} - {ks.format_offset(offset, style='file')}.csv")
    if out.exists():
        return out
    tmp = out.with_suffix(".csv.part")
    try:
        from overlay_csv import write_overlay_csv
        write_overlay_csv(str(csv_path), offset, str(tmp))
    except ImportError:                      # older kart_video_sync: plain copies
        shutil.copy2(csv_path, tmp)
    tmp.replace(out)
    return out


def telemetry_for(video, telemetry_dir=None, sync_dir=None, resync=False, save=True,
                  log=print):
    """Telemetry for a video, synchronising first if needed. Raises SyncError when
    there is none."""
    synced = [] if resync else find_synced(video)
    if synced:
        segments = [load_csv(p, off) for p, off in synced]
        for seg, (_, off) in zip(segments, synced):
            if seg.aligned and seg.laps:         # these files only have rough lap times
                seg.laps = exact_laps(seg.laps, seg.t[-1], off,
                                      raw_telemetry_files(video, telemetry_dir))
        tel = Telemetry(segments)
    else:
        files = raw_telemetry_files(video, telemetry_dir)
        if not files:
            raise SyncError("no telemetry CSV files found")
        matches = match_video(video, files, sync_dir, log)
        if not matches:
            raise SyncError("no telemetry file matches the engine sound")
        for p, off, r in matches:
            log(f"  matched {p.name}: offset {off:.3f} s, correlation {r:.3f}")
            if save:
                log(f"  saved {save_synced(video, p, off, sync_dir).name}")
        tel = Telemetry([load_csv(p, off) for p, off, _ in matches])
    for a, b in tel.conflicts():
        log(f"  WARNING: {a.name} and {b.name} disagree; using {a.name}. "
            "Move the wrong one away.")
    return tel
