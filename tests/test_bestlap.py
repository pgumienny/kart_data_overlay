import unittest

import numpy as np

from data_displayer import bestlap, telemetry
from tests.test_units import TempDir

R, SIDE = 15.0, 200.0                       # oval: two straights, two half circles
LAP = 2 * SIDE + 2 * np.pi * R


def oval(d):
    """Position after d metres from the line, in the middle of the south straight."""
    d = (np.asarray(d) + SIDE / 2) % LAP
    arc = np.pi * R
    a = (d - SIDE) / R
    b = (d - 2 * SIDE - arc) / R
    return np.select(
        [d < SIDE, d < SIDE + arc, d < 2 * SIDE + arc],
        [np.stack([d, 0 * d]), np.stack([SIDE + R * np.sin(a), R - R * np.cos(a)]),
         np.stack([2 * SIDE + arc - d, 0 * d + 2 * R])],
        np.stack([-R * np.sin(b), R + R * np.cos(b)]))


class BestLapTest(TempDir):
    def telemetry(self, speeds, shortcut=None):
        """One lap per speed (m/s), after 5 s of out-lap at 10 m/s."""
        t, d, line = [np.arange(-5, 0, 0.05)], [np.arange(-50, 0, 0.5)], [0.0]
        for n, v in enumerate(speeds):
            x = np.arange(0, LAP / v, 0.05)
            t.append(line[-1] + x)
            d.append(n * LAP + v * x)
            line.append(line[-1] + LAP / v)
        t, d = np.concatenate(t) + 5, np.concatenate(d)
        x, y = oval(d)
        if shortcut is not None:            # that lap drives a small circle at the line instead
            m = (t - 5 >= line[shortcut]) & (t - 5 < line[shortcut + 1])
            a = np.linspace(0, 2 * np.pi, m.sum())
            x[m], y[m] = SIDE / 2 + 20 * np.sin(a), 20 - 20 * np.cos(a)
        beacons = [round(c + 5, 3) for c in line]
        lat, lon = 40 + y / 111_320, -120 + x / (111_320 * np.cos(np.radians(40)))
        p = self.dir / "a.csv"
        p.write_text(f'"Duration","{t[-1] + .3}"\n"Beacon Markers",'
                     + ",".join(f'"{b}"' for b in beacons) + '\n\n'
                     '"Time","GPS Speed","GPS LatAcc","GPS LonAcc","RPM","GPS Latitude","GPS Longitude"\n'
                     '"s","km/h","g","g","rpm","deg","deg"\n'
                     + "".join(f"{a:.3f},36,0,0,3000,{b:.8f},{c:.8f}\n" for a, b, c in zip(t, lat, lon)))
        return telemetry.Telemetry([telemetry.load_csv(p, 100)])

    def test_cut_from_mid_corner_to_next_corner(self):
        clip, = bestlap.best_clips(self.telemetry([10, 12, 11, 10]), 1000)
        self.assertEqual(clip.lap, 3)
        self.assertAlmostEqual(clip.time, LAP / 12, delta=0.002)
        self.assertAlmostEqual(clip.lap_start - clip.start, (SIDE / 2 + np.pi * R / 2) / 10, delta=0.3)
        self.assertAlmostEqual(clip.end - clip.lap_end, SIDE / 2 / 11, delta=0.4)
        self.assertIsNone(clip.faster_off_video)

    def test_fixed_lead(self):
        clip, = bestlap.best_clips(self.telemetry([10, 12, 11, 10]), 1000, 3, 2)
        self.assertAlmostEqual(clip.lap_start - clip.start, 3)
        self.assertAlmostEqual(clip.end - clip.lap_end, 2)

    def test_lap_must_be_on_the_video(self):
        tel = self.telemetry([10, 11, 10, 12])
        ends = 105 + np.cumsum(LAP / np.array([10, 11, 10, 12]))
        clip, = bestlap.best_clips(tel, ends[2] + 20)
        self.assertEqual(clip.lap, 3)
        self.assertAlmostEqual(clip.faster_off_video, LAP / 12, delta=0.002)
        clip, = bestlap.best_clips(tel, ends[1] + 1)          # video ends before the corner
        self.assertAlmostEqual(clip.end, ends[1] + 1)
        self.assertEqual(bestlap.best_clips(tel, 120), [])

    def test_shortcut_is_not_the_best_lap(self):
        tel = self.telemetry([10, 11, 14, 10], shortcut=2)
        laps, = tel.lap_sessions()
        self.assertEqual(laps.shortcuts, {2})
        self.assertAlmostEqual(laps.best, LAP / 11, delta=0.002)
        self.assertEqual(bestlap.best_clips(tel, 1000)[0].lap, 3)


if __name__ == "__main__":
    unittest.main()
