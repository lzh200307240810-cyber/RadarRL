import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from env.simulation_env import SimulationEnv
from evaluation.experiment_log import ExperimentLog
from perception.belief import RadarCalibration, TargetBelief, UkfJpdaEstimator
from sim_engine import DeviceSchedule, World


SCENE = Path(__file__).resolve().parents[1] / "scenes" / "pulse_doppler.json"
C = 299_792_458.


class PulseDopplerTests(unittest.TestCase):
    def setUp(self):
        self.scene = json.loads(SCENE.read_text(encoding="utf-8"))
        self.host, self.a, self.b = self.scene["entities"]
        self.radar = self.host["sensors"][0]["radar"]
        self.pd = self.radar["pulse_doppler"]

    def world(self, seed=42):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            path.write_text(json.dumps(self.scene), encoding="utf-8")
            return World(path, seed=seed)

    def scan(self):
        return self.world().advance(5)["observations"][0]

    def test_one_action_reproduces_peaks_and_angles_from_iq(self):
        env = SimulationEnv(SCENE, decision_ticks=5, capture_truth=True, action_table=[
            DeviceSchedule(), DeviceSchedule(radars=[(1, 1)]),
        ])
        self.addCleanup(env.close)
        env.reset(seed=42)
        obs, _, _, _, info = env.step(1)
        self.assertEqual(info["sample_counts"]["radars"], {(1, 1): 1})
        self.assertEqual(info["receiver_frames"], ())
        frame, = obs["frames"]
        self.assertEqual(len(frame.measurements), 2)
        self.assertFalse(env.truth_frames()[0].source_ids_available)
        burst = frame.radar_burst
        cube = burst.iq
        self.assertEqual(cube.shape, (3, 32, 256))
        self.assertEqual(cube.dtype, np.complex64)
        with self.assertRaises(ValueError):
            cube.setflags(write=True)

        # Independent NumPy processing. No simulator geometry enters this reconstruction.
        width = burst.pulse_samples
        x = (np.arange(width) + .5) / width
        tb = burst.bandwidth_hz * width / burst.sample_rate_hz
        tx = np.sin(np.pi * x)**2 * np.exp(1j * np.pi * tb * (x - .5)**2)
        windows = np.lib.stride_tricks.sliding_window_view(cube, width, axis=2)
        compressed = windows @ tx.conj()
        slow_window = np.hanning(cube.shape[1] + 1)[:-1]
        rd = np.fft.fft(compressed * slow_window[None, :, None], axis=1)
        for hit, target in zip(frame.measurements, (self.a, self.b), strict=True):
            self.assertIsNone(hit.iq)
            self.assertFalse(hasattr(hit, "source_id"))
            d = round(hit.range_m * 2 * burst.sample_rate_hz / C)
            k = round(hit.measured_doppler_hz * cube.shape[1] / burst.prf_hz)
            self.assertEqual(k % cube.shape[1], np.argmax(abs(rd[0, :, d])))
            self.assertEqual(d, np.argmax(abs(rd[0, k])))
            y, z = np.angle(rd[1:, k, d] * rd[0, k, d].conj()) / np.pi
            self.assertAlmostEqual(np.sin(hit.elevation_rad), z, places=6)
            self.assertAlmostEqual(np.cos(hit.elevation_rad) * np.sin(hit.azimuth_rad), y, places=6)
            self.assertAlmostEqual(hit.radial_velocity_mps, -hit.measured_doppler_hz * C / (2 * burst.carrier_hz))

            # Only now compare with the analytic motion of the two test reflectors.
            velocity = np.array(target["velocity"])
            position = np.array(target["position"]) + velocity * frame.time
            distance = np.linalg.norm(position)
            self.assertAlmostEqual(hit.range_m, distance, delta=.7)
            self.assertAlmostEqual(hit.radial_velocity_mps, velocity @ position / distance, delta=.3)
            self.assertAlmostEqual(hit.azimuth_rad, np.arctan2(position[1], position[0]), delta=.06)
            self.assertAlmostEqual(hit.elevation_rad, np.arcsin(position[2] / distance), delta=.06)
        saved = cube.copy()
        del burst, frame, obs, info
        env.reset()
        np.testing.assert_array_equal(cube, saved)

    def test_rotated_moving_radar_and_local_angles(self):
        self.scene["entities"] = [self.host, self.a]
        self.host.update(velocity=[0, 5, 0], attitude=[0, 0, np.pi / 2])
        self.a.update(position=[-30, 80, 12], velocity=[0, 0, 0])
        self.pd["peak_power_w"] = 100
        hit, = self.scan().measurements
        distance = np.linalg.norm([30, 79.75, 12])
        self.assertAlmostEqual(hit.range_m, distance, delta=.25)
        self.assertAlmostEqual(hit.radial_velocity_mps, -5 * 79.75 / distance, delta=.2)
        self.assertAlmostEqual(hit.azimuth_rad, np.arctan2(30, 79.75), delta=.02)
        self.assertAlmostEqual(hit.elevation_rad, np.arcsin(12 / distance), delta=.02)

    def test_two_speeds_in_same_range_bin_and_velocity_alias(self):
        self.a.update(position=[99.4, 0, 0], velocity=[12, 0, 0])
        self.b.update(position=[100.6, 0, 0], velocity=[-12, 0, 0])
        frame = self.scan()
        hits = frame.measurements
        self.assertEqual(len(hits), 2)
        bins = {round(m.range_m * 2 * frame.radar_burst.sample_rate_hz / C) for m in hits}
        self.assertEqual(len(bins), 1)
        np.testing.assert_allclose(sorted(m.radial_velocity_mps for m in hits), [-12, 12], atol=.25)
        self.scene["entities"].pop()
        self.a["position"] = [100, 0, 0]
        self.a["velocity"] = [48, 0, 0]
        frame = self.scan()
        self.assertAlmostEqual(frame.measurements[0].radial_velocity_mps,
                               48 - frame.velocity_period_mps, delta=.25)

    def test_power_rcs_and_two_way_path_before_noise(self):
        self.scene["entities"] = [self.host, self.a]
        # Same seed isolates the echo from additive receiver noise.
        self.a.update(position=[90, 0, 0], velocity=[0, 0, 0], rcs_m2=0)
        noise = self.scan()
        self.assertFalse(noise.measurements)

        def energy():
            return np.linalg.norm(self.scan().radar_burst.iq - noise.radar_burst.iq)**2

        self.a["rcs_m2"] = 1.
        p = energy()
        self.a["rcs_m2"] = 4.
        self.assertAlmostEqual(energy() / p, 4., delta=.001)
        self.a["position"][0] = 180
        self.assertAlmostEqual(energy() / p, 4 / 16, delta=.001)
        self.pd["peak_power_w"] = 0
        self.assertEqual(energy(), 0.)

    def test_blank_gate_back_lobe_and_schedule(self):
        self.scene["entities"] = [self.host, self.a]
        for x in (10, -100, 400):
            self.a["position"] = [x, 0, 0]
            self.assertFalse(self.scan().measurements)
        self.a["position"] = [100, 0, 0]
        world = self.world()
        idle = world.advance(7, schedule=DeviceSchedule())["observations"][0]
        self.assertFalse(idle.sampled)
        self.assertIsNone(idle.radar_burst)
        self.assertIsNone(idle.velocity_period_mps)
        resumed = world.advance(3)["observations"][0]
        reference = self.world().advance(10)["observations"][-1]
        np.testing.assert_array_equal(resumed.radar_burst.iq, reference.radar_burst.iq)
        self.assertFalse(np.array_equal(resumed.radar_burst.iq,
                                        self.world(7).advance(10)["observations"][-1].radar_burst.iq))

    def test_ukf_velocity_update_with_moving_platform_and_log(self):
        self.scene["entities"] = [self.host, self.a]
        self.pd["retain_iq"] = False
        self.host["velocity"] = [4, 0, 0]
        self.a.update(position=[100, 0, 0], velocity=[16, 0, 0])
        batch = self.world().advance(5)
        frame, = batch["observations"]
        self.assertIsNone(frame.radar_burst)
        self.assertEqual(frame.platform_velocity_mps, (4., 0., 0.))
        prior = TargetBelief("A", [100, 0, 0, 5, 0, 0], np.diag([4, 4, 4, 100, 4, 4]))
        radar = RadarCalibration((.7, .04, .04), .95, .1, 340, radial_velocity_std_mps=.3)
        estimator = UkfJpdaEstimator([prior], {(1, 1): radar})
        estimator.reset(.01)
        result = estimator.update({**batch, "frames": batch["observations"]})
        self.assertAlmostEqual(result.tracks[0].mean[3], 16., delta=.5)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "radar.sqlite"
            with ExperimentLog(path, ("unknown",), {}) as log:
                log.append({**batch, "action": 1}, result)
            with closing(sqlite3.connect(path)) as db:
                row = db.execute("SELECT radial_velocity_mps, measured_doppler_hz, snr_db FROM measurements").fetchone()
                hit, = frame.measurements
                self.assertEqual(row, (hit.radial_velocity_mps, hit.measured_doppler_hz, hit.snr_db))

    def test_invalid_configuration(self):
        for key, bad in (("pulses", 13), ("prf_hz", 100), ("prf_hz", 1e6),
                         ("bandwidth_hz", 200e6), ("cell_pfa", 0), ("fast_samples", 40)):
            with self.subTest(key=key, bad=bad):
                self.radar["pulse_doppler"] = {**self.pd, key: bad}
                with self.assertRaisesRegex(RuntimeError, "pulse_doppler"):
                    self.world()
        self.radar["pulse_doppler"] = self.pd
        self.radar["range_std_m"] = 1.
        with self.assertRaisesRegex(RuntimeError, "pulse_doppler"):
            self.world()
        del self.radar["range_std_m"]
        self.a["rcs_m2"] = -1
        with self.assertRaisesRegex(RuntimeError, "rcs_m2"):
            self.world()
