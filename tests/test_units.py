import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_displayer import hud, sync, telemetry, trackmap
from data_displayer.cli import bitrate, seconds

AIM = '''"Format","AiM CSV File"
"Beacon Markers","1.0","2.0"

"Time","GPS Speed","GPS LatAcc","GPS LonAcc","RPM"
"s","{unit}","g","g","rpm"

'''


def write_aim(path, unit="km/h", seconds=20, speed=lambda t: 3 * t, rpm=lambda t: 1000 + 100 * t):
    t = np.arange(0, seconds, 0.05)
    Path(path).write_text(AIM.format(unit=unit) + "".join(
        f'"{x:.3f}","{speed(x):.4f}","0.5","-0.2","{rpm(x):.4f}"\n' for x in t))
    return Path(path)


class TempDir(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def touch(self, *names):
        for n in names:
            (self.dir / n).touch()


class TelemetryTest(TempDir):
    def test_raw_file_is_shifted_by_offset(self):
        seg = telemetry.load_csv(write_aim(self.dir / "1.csv"), 100.0)
        d = seg.sample([99.9, 100.0, 110.025, 130.0])
        np.testing.assert_allclose(d["speed"], [np.nan, 0, 30.075, np.nan], atol=1e-6)
        np.testing.assert_allclose(d["rpm"][1:3], [1000, 2002.5])

    def test_aligned_file_ignores_offset_and_converts_speed(self):
        p = self.dir / "a.csv"
        p.write_text("time (ms),speed (m/s),gps latacc (g),gps lonacc (g),engine (rpm),lap\n"
                     "33925,10,0,0,3000,1\n33975,20,0,0,4000,1\n")
        seg = telemetry.load_csv(p, 33.925)
        self.assertTrue(seg.aligned)
        self.assertAlmostEqual(seg.sample([33.95])["speed"][0], 54.0)

    def test_mph_and_unknown_units(self):
        seg = telemetry.load_csv(write_aim(self.dir / "1.csv", "mph"), 0)
        self.assertAlmostEqual(seg.sample([10])["speed"][0], 30 * 1.609344)
        with self.assertRaises(telemetry.TelemetryError):
            telemetry.load_csv(write_aim(self.dir / "2.csv", "knots"), 0)

    def test_raw_without_offset_and_junk_are_rejected(self):
        with self.assertRaises(telemetry.TelemetryError):
            telemetry.load_csv(write_aim(self.dir / "1.csv"))
        (self.dir / "junk.csv").write_text("a,b,c\n1,2,3\n")
        with self.assertRaises(telemetry.TelemetryError):
            telemetry.load_csv(self.dir / "junk.csv", 0)

    def test_two_sessions_with_a_gap(self):
        a = telemetry.load_csv(write_aim(self.dir / "1.csv"), 0)
        b = telemetry.load_csv(write_aim(self.dir / "2.csv"), 60)
        tel = telemetry.Telemetry([a, b])
        d = tel.sample(np.array([10.0, 40.0, 70.0]))["speed"]
        np.testing.assert_allclose(d, [30, np.nan, 30], atol=1e-6)
        self.assertEqual(tel.conflicts(), [])

    def test_conflicting_files_are_reported(self):
        wave = lambda t: 4000 + 1500 * np.sin(t)
        a = telemetry.load_csv(write_aim(self.dir / "1.csv", rpm=wave), 0)
        same = telemetry.load_csv(write_aim(self.dir / "2.csv", rpm=wave), 0.02)
        other = telemetry.load_csv(write_aim(self.dir / "3.csv", rpm=wave), 2)
        self.assertEqual(telemetry.Telemetry([a, same]).conflicts(), [])
        self.assertEqual(len(telemetry.Telemetry([a, other]).conflicts()), 1)


class SyncTest(TempDir):
    def test_parse_offset(self):
        for name, want in [("GX01 - 2m16s100ms.csv", 136.1), ("GX01 - -0m12s500ms.csv", -12.5),
                           ("GX01 - 1m41s325ms - merged.csv", 101.325),
                           ("GX010 - 1m00s000ms.csv", None), ("20.csv", None)]:
            got = sync.parse_offset(name, "GX01")
            self.assertEqual(got, None if want is None else approx(want), name)

    def test_rendered_videos_are_not_sources(self):
        self.touch("A.MP4", "A_data.MP4", "A_overlay.mp4", "A_overlay.part.mp4", "B_overlay.mp4",
                   "my_kart.mov", "x.csv", "._A.MP4")
        self.assertEqual([p.name for p in sync.list_videos(self.dir)], ["A.MP4", "my_kart.mov"])

    def test_raw_files_exclude_synced_copies(self):
        self.touch("A.MP4", "19.csv", "A - 0m01s000ms.csv")
        got = sync.raw_telemetry_files(self.dir / "A.MP4")
        self.assertEqual([p.name for p in got], ["19.csv"])
        (self.dir / "telemetry").mkdir()
        self.touch("telemetry/7.csv")
        got = sync.raw_telemetry_files(self.dir / "A.MP4")
        self.assertEqual([p.name for p in got], ["7.csv"])


def approx(x):
    class Approx(float):
        def __eq__(self, other):
            return other is not None and abs(float(self) - other) < 1e-9
        __hash__ = float.__hash__
    return Approx(x)


class HudTest(unittest.TestCase):
    def setUp(self):
        self.h = hud.Hud(0.5, max_speed=80, max_rpm=6000, max_g=1.5)

    def frame(self, *a):
        w, h = self.h.size
        return np.frombuffer(self.h.render(*a), np.uint8).reshape(h, w, 4).astype(int)

    def dot(self, g_lat, g_lon):
        """Centre of the orange dot relative to the g circle, in panel pixels."""
        f = self.frame(40, 3000, g_lat, g_lon)
        s = self.h.s
        x0, y0 = int((hud.G_C[0] - 200) * s), int((hud.G_C[1] - 170) * s)
        sub = f[y0:int((hud.G_C[1] + 170) * s), x0:int((hud.G_C[0] + 200) * s)]
        ys, xs = np.nonzero(np.abs(sub[..., :3] - hud.DOT[:3]).sum(axis=2) < 30)
        return xs.mean() + x0 - hud.G_C[0] * s, ys.mean() + y0 - hud.G_C[1] * s

    def test_dot_shows_felt_force(self):
        r = hud.G_R * self.h.s
        for g, want in [((-1.5, 0), (r, 0)), ((1.5, 0), (-r, 0)),        # left, right turn
                        ((0, -0.75), (0, -r / 2)), ((0, 0.75), (0, r / 2)),  # brake, throttle
                        ((-9, 0), (r, 0))]:                              # clamped to the edge
            np.testing.assert_allclose(self.dot(*g), want, atol=1.5, err_msg=str(g))

    def test_dial_and_bar_fill_in_proportion(self):
        s = self.h.s
        for f in (0.0, 0.25, 0.5, 1.0):
            a = self.frame(80 * f, 6000 * f, 0, 0)
            y = int((hud.BAR[1] + 25) * s)
            row = a[y, int(hud.BAR[0] * s):int(hud.BAR[2] * s), :3]
            lit = (np.ptp(row, axis=1) > 60).sum() / \
                (np.ptp(self.h.on[y, int(hud.BAR[0] * s):int(hud.BAR[2] * s), :3].astype(int),
                        axis=1) > 60).sum()
            self.assertAlmostEqual(lit, f, delta=0.03)
            r = hud.S_R - hud.S_W / 2
            deg = np.radians(np.arange(hud.A0 + 1, hud.A1 - 1, 1))
            px = a[((hud.S_C[1] + r * np.sin(deg)) * s).astype(int),
                   ((hud.S_C[0] + r * np.cos(deg)) * s).astype(int)]
            self.assertAlmostEqual((px[:, 2] > 200).mean(), f, delta=0.02)

    def test_missing_data_gives_blank_panel(self):
        self.assertEqual(self.h.render(np.nan, 1, 0, 0), self.h.blank)


def write_square_lap(path, laps=2, bad_fix=False):
    """200 m square driven clockwise from the south-west corner, 10 m/s; the north side at
    20 m/s. One lap: west 0-20 s, north 20-30 s, east 30-50 s, south 50-70 s."""
    lap = [0, 20, 30, 50, 70]
    t = np.arange(0, 70 * laps, 0.05)
    east = np.interp(t % 70, lap, [0, 0, 200, 200, 0])
    north = np.interp(t % 70, lap, [0, 200, 200, 0, 0])
    lat = 40 + north / 111_320
    lon = -120 + east / (111_320 * np.cos(np.radians(40)))
    if bad_fix:
        lat[100:110] = lon[100:110] = 0
    v = np.where((t % 70 >= 20) & (t % 70 < 30), 72, 36)
    Path(path).write_text(
        '"Time","GPS Speed","GPS LatAcc","GPS LonAcc","RPM","GPS Latitude","GPS Longitude"\n'
        '"s","km/h","g","g","rpm","deg","deg"\n'
        + "".join(f"{a:.3f},{b},0,0,3000,{c:.8f},{d:.8f}\n" for a, b, c, d in zip(t, v, lat, lon)))
    return Path(path)


class TrackMapTest(TempDir):
    def load(self, **kw):
        tel = telemetry.Telemetry([telemetry.load_csv(
            write_square_lap(self.dir / "1.csv", **kw), 0)])
        return tel, trackmap.TrackMap.from_telemetry(tel)

    def test_north_is_up_and_dot_follows_the_kart(self):
        tel, m = self.load()
        w, h = m.size
        p = trackmap.PAD
        for t, want in [(0, (p, h - p)), (20, (p, p)), (30, (w - p, p)), (50, (w - p, h - p))]:
            d = tel.sample(np.array([t]))
            np.testing.assert_allclose(m.position(d["lat"][0], d["lon"][0]), want, atol=2)
            diff = np.frombuffer(m.render(d["lat"][0], d["lon"][0]), np.uint8).astype(int) \
                - np.frombuffer(m.blank, np.uint8)
            ys, xs = np.nonzero(np.abs(diff).reshape(h, w, 4).sum(axis=2) > 60)
            np.testing.assert_allclose(((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2),
                                       want, atol=3)

    def test_fast_is_red_and_slow_is_green(self):
        _, m = self.load()
        w, h = m.size
        north, south = m.base[trackmap.PAD, w // 2], m.base[h - trackmap.PAD, w // 2]
        np.testing.assert_allclose(north[:3], trackmap.SPEED_STOPS[-1][1], atol=12)
        np.testing.assert_allclose(south[:3], trackmap.SPEED_STOPS[0][1], atol=12)

    def test_lost_fix_does_not_wreck_the_map(self):
        tel, m = self.load(bad_fix=True)
        self.assertEqual(m.size, self.load()[1].size)
        d = tel.sample(np.array([5.2]))
        self.assertEqual(d["speed"][0], 36)                        # gauges keep working
        self.assertEqual(m.render(d["lat"][0], d["lon"][0]), m.blank)

    def test_no_map_without_position(self):
        tel = telemetry.Telemetry([telemetry.load_csv(write_aim(self.dir / "1.csv"), 0)])
        self.assertIsNone(trackmap.TrackMap.from_telemetry(tel))


class CliTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(seconds("1:35.5"), 95.5)
        self.assertEqual(seconds("1:00:01"), 3601)
        self.assertEqual(bitrate("50M"), 50_000_000)


if __name__ == "__main__":
    unittest.main()
