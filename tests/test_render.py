"""End-to-end tests on small generated videos (need ffmpeg)."""

import contextlib
import io
import shutil
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from data_displayer import hud, video
from data_displayer.cli import main
from data_displayer.sync import SyncError
from tests.test_units import TempDir, write_aim, write_square_lap


def run(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(a) for a in args])
    return code, out.getvalue()


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class RenderTest(TempDir):
    def make_video(self, name, seconds=6):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        f"color=c=gray:s=1280x720:r=60000/1001:d={seconds}", "-f", "lavfi", "-i",
                        f"sine=d={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", str(self.dir / name)], check=True)
        return self.dir / name

    def bar_fraction(self, path, t):
        """How much of the RPM bar is lit in the frame shown at video time t."""
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(path),
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(720, 1280, 3).astype(int)
        s = 720 / 2160
        x0, y0 = 1280 - 20 - hud.W * s, 720 - 20 - hud.H * s
        row = a[int(y0 + 151 * s), int(x0 + hud.BAR[0] * s):int(x0 + hud.BAR[2] * s)]
        lit = np.nonzero(np.ptp(row, axis=1) > 60)[0]
        return (lit.max() + 1) / len(row) if len(lit) else 0.0

    def test_batch(self):
        for n in ("A.mp4", "B.mp4", "C.mp4"):
            self.make_video(n)
        shutil.copy(self.dir / "A.mp4", self.dir / "A_data.mp4")
        # engine jumps from 0 to 3000 of 6000 rpm at logger time 2 s = video time 3 s
        write_aim(self.dir / "A - 0m01s000ms.csv", rpm=lambda t: 3000 if t >= 2 else 0)
        write_aim(self.dir / "B - 9m00s000ms.csv")                 # outside the video

        code, out = run("batch", self.dir, "--dry-run", "--max-rpm", 6000)
        self.assertEqual(code, 0, out)
        self.assertFalse((self.dir / "A_overlay.mp4").exists())
        self.assertNotIn("A_data", out)

        code, out = run("batch", self.dir, "--max-rpm", 6000)
        self.assertEqual(code, 0, out)
        self.assertEqual([p.name for p in self.dir.glob("*_overlay*")], ["A_overlay.mp4"], out)
        self.assertRegex(out, r"B\.mp4 +skipped: telemetry doesn't cover")
        self.assertRegex(out, r"C\.mp4 +skipped: ")

        result = self.dir / "A_overlay.mp4"
        self.assertAlmostEqual(video.probe(result).duration, 6, delta=0.1)
        self.assertAlmostEqual(self.bar_fraction(result, 2.90), 0, delta=0.02)
        self.assertAlmostEqual(self.bar_fraction(result, 3.10), 0.5, delta=0.03)
        streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
                                  "-of", "csv=p=0", str(result)], capture_output=True, text=True)
        self.assertEqual(streams.stdout.split(), ["hevc", "aac"])

        self.assertRegex(run("batch", self.dir)[1], r"A\.mp4 +skipped: already rendered")

    def test_clip_keeps_sync(self):
        v = self.make_video("A.mp4")
        c = write_aim(self.dir / "log.csv", rpm=lambda t: 3000 if t >= 2 else 0)
        out = self.dir / "clip.mp4"
        code, log = run("render", v, "--csv", c, "--offset", "0:01", "--start", 2, "--duration", 2,
                        "--max-rpm", 6000, "--codec", "h264", "-o", out)
        self.assertEqual(code, 0, log)
        self.assertAlmostEqual(video.probe(out).duration, 2, delta=0.1)
        self.assertAlmostEqual(self.bar_fraction(out, 0.90), 0, delta=0.02)
        self.assertAlmostEqual(self.bar_fraction(out, 1.10), 0.5, delta=0.03)

    def test_map_is_placed_top_right(self):
        v = self.make_video("A.mp4", 2)
        c = write_square_lap(self.dir / "log.csv")
        shot = {}
        for where in ("top-right", "none"):
            out = self.dir / f"{where}.png"
            code, log = run("preview", v, "--csv", c, "--offset", 0, "--at", 1, "--max-rpm", 6000,
                            "--map-position", where, "-o", out)
            self.assertEqual(code, 0, log)
            shot[where] = np.asarray(Image.open(out).convert("RGB")).astype(int)
        ys, xs = np.nonzero(np.abs(shot["top-right"] - shot["none"]).sum(axis=2) > 30)
        self.assertEqual((xs.max(), ys.min()), (1280 - 20 - 1, 20))      # 60/2160 margin
        self.assertLess(ys.max(), 720 - 20 - hud.H / 3)                  # gauges unaffected

        code, log = run("render", v, "--csv", c, "--offset", 0, "--max-rpm", 6000)
        self.assertEqual(code, 0, log)
        self.assertAlmostEqual(self.bar_fraction(self.dir / "A_overlay.mp4", 1), 0.5, delta=0.03)
        code, log = run("preview", v, "--csv", c, "--offset", 0, "--at", 1,
                        "--map-position", "bottom-right")
        self.assertEqual(code, 1)
        self.assertIn("overlap", log)

    def test_icloud_only_video_is_not_opened(self):
        v = self.dir / "A.mp4"
        v.touch()
        write_aim(self.dir / "A - 0m01s000ms.csv")
        with mock.patch("data_displayer.sync.SF_DATALESS", -1), \
                mock.patch("data_displayer.sync.os.stat") as stat, \
                mock.patch("subprocess.run") as ran:
            stat.return_value.st_flags, stat.return_value.st_size = 1, 1000
            with self.assertRaisesRegex(SyncError, "only in iCloud"):
                video.probe(v)
        ran.assert_not_called()

    def test_dropped_frames_are_reported(self):
        v = self.make_video("A.mp4", 2)
        c = write_aim(self.dir / "log.csv")
        base = ("render", v, "--csv", c, "--offset", 0, "--overwrite")
        self.assertNotIn("dropped", run(*base)[1])
        real = video._filter
        with mock.patch.object(video, "_filter", lambda *a: real(*a).replace(
                "[0:v]", "[0:v]select='not(between(n,30,34))'[d];[d]", 1)):
            code, out = run(*base)
        self.assertEqual(code, 0, out)
        self.assertRegex(out, "dropped [45] frames")

    def test_terminate_leaves_nothing_behind(self):
        v = self.make_video("A.mp4", 60)
        c = write_aim(self.dir / "log.csv")
        p = subprocess.Popen([sys.executable, "-m", "data_displayer", "render", str(v), "--csv",
                              str(c), "--offset", "0"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        part = self.dir / "A_overlay.part.mp4"
        deadline = time.monotonic() + 15
        while not part.exists() and p.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(part.exists())
        p.terminate()
        self.assertEqual(p.wait(10), 130)
        self.assertEqual(sorted(f.name for f in self.dir.iterdir()), ["A.mp4", "log.csv"])

    def test_refuses_unsafe_output_and_cleans_up(self):
        v = self.make_video("A.mp4", 2)
        before = v.read_bytes()
        c = write_aim(self.dir / "log.csv")
        base = ("render", v, "--csv", c, "--offset", 0)
        self.assertEqual(run(*base, "-o", v, "--overwrite")[0], 1)
        usage = shutil.disk_usage(self.dir)._replace(free=video.RESERVE_BYTES)
        with mock.patch("shutil.disk_usage", return_value=usage):
            code, out = run(*base)
        self.assertEqual(code, 1)
        self.assertIn("not enough disk space", out)
        with mock.patch.object(video, "_filter", return_value="nonsense"):
            code, out = run(*base)
        self.assertEqual(code, 1)
        self.assertIn("ffmpeg failed", out)
        self.assertEqual(v.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["A.mp4", "log.csv"])


if __name__ == "__main__":
    unittest.main()
