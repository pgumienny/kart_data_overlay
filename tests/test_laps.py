import unittest
from pathlib import Path

import numpy as np

from data_displayer import delta, laps, laptimer, telemetry
from data_displayer.video import Style, _corners
from tests.test_units import TempDir, write_square_lap

HEAD = '"Duration","{d}"\n"Beacon Markers",{b}\n\n'


def with_beacons(path, beacons, duration, **kw):
    write_square_lap(path, **kw)
    body = Path(path).read_text()
    Path(path).write_text(HEAD.format(d=duration, b=",".join(f'"{b}"' for b in beacons)) + body)
    return Path(path)


class LapsTest(unittest.TestCase):
    def test_state_through_a_session(self):
        # out-lap, laps of 50, 45 and 48 s, then the logger stops during lap 5
        x = laps.from_beacons([30, 80, 125, 173, 190], 190, 100)
        for t, want in [(99, (None, None, None, None)), (110, (1, 10, None, None)),
                        (130, (2, 0, None, None)), (179.9, (2, 49.9, None, None)),
                        (180, (3, 0, 50, 50)), (225, (4, 0, 45, 45)),
                        (280, (5, 7, 48, 45)), (291, (None, None, 48, 45))]:
            for got, exp in zip(x.state(t), want):
                self.assertEqual(got is None, exp is None, t)
                if exp is not None:
                    self.assertAlmostEqual(got, exp, places=6, msg=str(t))

    def test_double_trigger_is_not_a_lap(self):
        x = laps.from_beacons([142.0, 149.1, 224.6, 293.7, 455.9], 455.9, 0)
        self.assertEqual(x.state(150), (3, 150 - 149.1, None, None))
        self.assertAlmostEqual(x.best, 69.1)
        # also when it is longer than the fixed minimum but far from a normal lap
        self.assertAlmostEqual(laps.from_beacons([10, 30, 95, 160, 200], 200, 0).best, 65)

    def test_text(self):
        for v, d, want in [(46.213, 3, "46.213"), (67.389, 3, "1:07.389"), (59.9996, 3, "1:00.000"),
                           (68.616, 2, "1:08.62"), (None, 3, "--.---")]:
            self.assertEqual(laptimer.lap_text(v, d), want)
        for v, want in [(0, "0:00.0"), (32.49, "0:32.4"), (59.99, "0:59.9"), (725.3, "12:05.3")]:
            self.assertEqual(laptimer.clock_text(v), want)


class LapFilesTest(TempDir):
    def test_merged_file_is_not_used_for_laps(self):
        a = telemetry.load_csv(with_beacons(self.dir / "a.csv", [20, 90, 139.95], 139.95), 0)
        b = telemetry.load_csv(with_beacons(self.dir / "b.csv", [30, 100, 139.95], 139.95), 210)
        m = telemetry.load_csv(with_beacons(self.dir / "m.csv", [20, 90, 240, 310, 349.95],
                                            349.95, laps=5), 0)
        tel = telemetry.Telemetry([a, b, m])
        self.assertEqual(sorted(x.start for x in tel.lap_sessions()), [0, 210])

    def test_missed_laps_come_from_gps(self):
        # the logger saw the line once, half way up the west side, but the kart did 5 laps
        seg = telemetry.load_csv(with_beacons(self.dir / "a.csv", [10, 349.95], 349.95, laps=5), 7)
        got, = telemetry.Telemetry([seg]).lap_sessions()
        np.testing.assert_allclose(got.crossings, 7 + 10 + 70 * np.arange(5), atol=0.02)
        self.assertEqual(got.decimals, 2)

    def test_rough_lap_column_gets_exact_times(self):
        real = [20.013, 90.047, 160.021, 209.95]
        raw = with_beacons(self.dir / "raw.csv", real, 209.95, laps=3)
        other = with_beacons(self.dir / "other.csv", [21, 91, 161, 209.95], 209.95, laps=3)
        t = np.arange(0, 209.95, 0.05) + 33.925
        lap = 1 + np.sum(t[:, None] - 33.925 >= np.array(real[:-1]), axis=1)
        rough = laps.from_lap_column(t, lap, 33.925)
        self.assertEqual((rough.decimals, len(rough.crossings)), (1, 3))
        exact = laps.exact_laps(rough, t[-1], 33.925, [self.dir / "none.csv", other, raw])
        self.assertEqual(exact.decimals, 3)
        self.assertAlmostEqual(exact.best, 69.974, places=6)
        self.assertIs(laps.exact_laps(rough, t[-1], 33.925, [other]), rough)

    def test_lap_times_stay_exact_after_1000_s(self):
        p = self.dir / "a.csv"
        p.write_text('"Duration","1100"\n"Beacon Markers","956.281","1020.88","1084.71","1100"\n'
                     '"Segment Times","15:56.281","1:04.603","1:03.825","0:15.291"\n\n')
        x = laps.from_beacons(*laps.read_beacons(p), 0)
        np.testing.assert_allclose(np.diff(x.crossings), [64.603, 63.825], atol=1e-6)

    def test_no_timer_without_crossings(self):
        seg = telemetry.load_csv(write_square_lap(self.dir / "a.csv"), 0)
        self.assertIsNone(laptimer.LapTimer.from_telemetry(telemetry.Telemetry([seg])))


class DeltaTest(TempDir):
    """Laps of a 1000 m circle, each at its own speeds in the two halves."""

    def timer(self, laps_, whole=False, detour=None):
        t, dist, edges = [], [], [0.0]
        for n, (a, b) in enumerate(laps_):                  # seconds for each half
            x = np.arange(0, a + b, 0.05)
            t.append(x + edges[-1])
            dist.append(1000 * n + np.interp(x, [0, a, a + b], [0, 500, 1000]))
            edges.append(edges[-1] + a + b)
        t, dist = np.concatenate(t), np.concatenate(dist)
        r = np.full(len(t), 1000 / 2 / np.pi)
        if detour:
            r[(t > detour[0]) & (t < detour[1])] += 40
        ang = dist / 1000 * 2 * np.pi
        lat = 40 + r * np.cos(ang) / 111_320
        lon = -120 + r * np.sin(ang) / (111_320 * np.cos(np.radians(40)))
        x = laps.Laps(-10, edges[-1], edges[:-1], trace=delta.Trace(t, lat, lon))
        return laptimer.LapTimer(0.3, [x], whole_session=whole), x

    def test_delta_at_the_same_place(self):
        # best lap: 25 + 25 s. Next lap loses 2 s in the first half, gains 3 s in the second.
        timer, x = self.timer([(25, 25), (27, 22), (24, 24)])
        for t, want in [(50 + 13.5, 1), (50 + 27, 2), (50 + 27 + 11, 0.5), (50 + 48.9, -1),
                        (99 + 12, -1.5), (99 + 24, -3), (99 + 36, -2)]:   # now against 27 + 22
            self.assertAlmostEqual(timer.delta(x, t), want, delta=0.03, msg=str(t))
        self.assertIsNone(timer.delta(x, 20))                       # nothing to compare with yet
        self.assertIsNone(timer.delta(x, -5))                       # out-lap

    def test_against_the_final_best(self):
        timer, x = self.timer([(25, 25), (27, 22), (24, 24), (30, 30)], whole=True)
        self.assertAlmostEqual(timer.delta(x, 25), 1, delta=0.03)
        self.assertAlmostEqual(timer.delta(x, 99 + 30), 0, delta=0.01)
        self.assertEqual(timer.texts(10)[4], "48.000")

    def test_leaving_the_line_and_coming_back(self):
        timer, x = self.timer([(25, 25), (27, 22), (24, 24)], detour=(60, 65))
        self.assertTrue(np.isnan(timer.delta(x, 62)))
        self.assertAlmostEqual(timer.delta(x, 50 + 27), 2, delta=0.03)

    def test_text(self):
        for v, want in [(0.344, "+0.34"), (-0.126, "-0.13"), (-0.001, "+0.00"), (None, "-.--"),
                        (np.nan, "-.--"), (250, "+99.99")]:
            self.assertEqual(laptimer.delta_text(v), want)


class CornersTest(unittest.TestCase):
    def test_panels_avoid_each_other(self):
        self.assertEqual(_corners(Style()),
                         {"gauges": "bottom-right", "map": "top-right", "timer": "top-left"})
        for gauges in ("top-left", "top-right", "bottom-left", "bottom-right"):
            for m in (None, "top-left", "bottom-left"):
                if m != gauges:
                    self.assertEqual(len(set(_corners(Style(gauges, m)).values())), 3, (gauges, m))


if __name__ == "__main__":
    unittest.main()
