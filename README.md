# data-displayer

Overlays **speed, g-force, engine RPM, a track map and a lap timer** from a kart data logger
on onboard video.
Works with [kart_video_sync](https://github.com/pgumienny/kart_video_sync), which lines
the telemetry up with the video by engine sound.

## Setup

Needs Python 3.10+, [ffmpeg](https://ffmpeg.org/) on the `PATH`, and a copy of
kart_video_sync.

```bash
git clone https://github.com/pgumienny/kart_video_sync.git
git clone https://github.com/pgumienny/kart_data_overlay.git
cd kart_data_overlay
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/data-displayer --help
```

Any Python that already has kart_video_sync's packages plus Pillow also works without
installing: run `python -m data_displayer ...` from this folder.

kart_video_sync is looked for next to this folder, in `~/kart_sync/kart_video_sync` and in
`~/kart_video_sync`. For another place use `--sync-dir` or set `KART_VIDEO_SYNC_DIR`.

## Usage

```bash
data-displayer batch path/to/race-day --dry-run       # what would be rendered, and how big
data-displayer batch path/to/race-day                 # every video that has telemetry
data-displayer preview GX010041.MP4 --at 5:00         # one frame, to check look and sync
data-displayer render GX010041.MP4                    # one video
data-displayer render GX010041.MP4 --start 5:00 --duration 20 -o clip.mp4
data-displayer best-lap path/to/race-day              # the fastest laps as separate clips
```

`GX010041.MP4` becomes `GX010041_overlay.mp4`. Sources are never changed, and existing
outputs are kept unless you pass `--overwrite`, so an interrupted batch can simply be
started again.

Useful options (`data-displayer batch --help` lists all):

| Option | |
|---|---|
| `--output-dir DIR` | batch: write somewhere else, e.g. an external disk |
| `--position`, `--scale` | corner (`bottom-right`, `top-left`, ...) and size of the gauges |
| `--map-position` | where the track map goes (default `top-right`), or `none` |
| `--timer-position` | where the lap timer goes (default `top-left`), or `none` |
| `--best session` | show and compare with the session's final best lap instead of the best so far |
| `--units mph` | default is km/h |
| `--max-speed`, `--max-rpm`, `--max-g` | gauge limits; by default they fit each video's data |
| `--height 1080` | smaller picture |
| `--bitrate 30M`, `--codec h264` | default: HEVC at the source's bitrate |
| `--resync` | match again although a synced CSV exists |
| `--csv FILE --offset 1:41.325` | render/preview: give telemetry and offset by hand |

## Where the telemetry comes from

For each video:

1. **Already synced:** `<video> - 4m42s870ms.csv` next to the video, as written by
   kart_video_sync's `batch_sync.py`. Both of its formats work (re-timed CSV and plain copy
   of the logger file).
2. **Otherwise** the video is matched against the logger CSVs using kart_video_sync's code
   (about half a minute per video), and the result is saved under that same name. Logger files
   are taken from `--telemetry DIR`, else `telemetry/` next to the video, else the video's
   own folder.

If the camera ran through several logger sessions, all of them are used. Videos without
matching telemetry, and clips under 2 minutes that were never synced, are skipped and listed.
Rendered videos (`*_overlay`, `<video>_data.MP4`, ...) are not treated as sources.

## Reading the gauges

- The **g dot shows the force the driver feels**: right in a left turn, up when braking.
  Rings are 0.5 g apart; the number is the combined g-force.
- The **track map** (north up) is drawn from the logger's GPS: the route coloured by speed,
  green = slow to red = fast, averaged over all laps, with a white dot at the kart. It is left
  out if the CSV has no GPS position.
- The **lap timer** shows lap number, running time, delta, last lap and the best lap *so far*. Laps are
  numbered as in the logger: lap 1 is the out-lap, which gets no lap time. If the video spans
  several logger sessions, each starts afresh.
- The **delta** compares the current lap with the best lap at the same place on the track:
  green `-0.34` is 0.34 s ahead of it, red `+0.12` is behind. It starts once there is a best lap to
  compare with, and is blank when the kart is more than 12 m off that lap's line (pit lane, another
  route) or there is no GPS.
- `--` means there is no telemetry at that moment, e.g. before the logger started.

## Lap times

Laps come from the start/finish crossings the logger recorded, so they equal the logger's own
times to the millisecond. A few cases are handled specially:

- The logger's last "beacon" is just the end of the session, not a finished lap.
- "Laps" under 15 s or under half a normal lap (the line triggering twice) don't count.
- Laps over a clearly shorter route (a connecting road) can't be the best lap, although the logger
  times them as normal laps.
- If the logger saw the line but timed no laps, which happens when the track is driven in the
  other direction, passes of the same spot are counted from GPS. Those times are shown with two
  decimals and were within 0.03 s of the logger's in a comparison.
- kart_video_sync's re-timed CSVs only keep a lap number per row. The exact times are looked up in
  the original logger file; without it they are shown with one decimal.

## Fastest lap clips

`best-lap` renders the fastest lap of each logger session as `<video>_best_lap.mp4` (`_1`, `_2`, ...
if the video has several sessions). The clip runs from the middle of the last corner before the lap
to the beginning of the first corner after it, so the whole lap time is seen running and then shown.

- A corner turns the kart at least 25 degrees while tighter than 25 m radius; faster bends are
  ignored. The place is agreed on over all laps of the session. `--lead-in` and `--lead-out`
  (seconds) override it.
- Only laps that are completely on the video count. If the session's best lap isn't, the fastest
  filmed one is used and this is mentioned.
- `--dry-run` shows the laps and cut points without rendering.

## Good to know

- 4K60 renders at about 0.8x real time on an M1 Pro: 17 min of video takes about 21 min.
- Output is about as large as the source. A render that would not fit on the disk is
  refused before it starts.
- Videos that are only in iCloud are skipped rather than downloaded; download them in Finder
  first (right-click, Download Now).
- Audio is copied unchanged. GoPro's embedded sensor track is not carried over.

## Tests

```bash
python -m unittest
```

## License

MIT, see [LICENSE](LICENSE).
