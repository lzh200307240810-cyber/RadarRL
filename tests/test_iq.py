import gc
import json
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from env.simulation_env import SimulationEnv
from evaluation.experiment_log import ExperimentLog
from experiments.emitter_tracking import CATEGORICAL_SCENE, SCENE, make_estimator
from perception.baseband import IqLikelihood, MODES, SAMPLE_RATE_HZ, SAMPLES, probabilities
from sim_engine import World


def single_emitter(mode, signal_power=0.1, detection=1.0):
    scene = json.loads(SCENE.read_text(encoding="utf-8"))
    scene["entities"].pop()
    scene["entities"][1]["emitter_modes"] = [{"tick": 0, "mode": mode}]
    radar = scene["entities"][0]["sensors"][0]["radar"]
    radar.update(detection_probability=detection, false_alarms_per_scan=0)
    radar["iq_receiver"]["signal_power"] = signal_power
    with TemporaryDirectory() as directory:
        path = Path(directory) / "scene.json"
        path.write_text(json.dumps(scene), encoding="utf-8")
        return World(path)


def advance(world, ticks=5, sample=True):
    batch = world.advance(ticks, sample_sensors=sample)
    return dict(tick=batch["tick"], time=batch["time"], frames=batch["observations"])


class BasebandTests(unittest.TestCase):
    def test_iq_view_retains_frame_across_reset_and_world_destruction(self):
        world = single_emitter("vs")
        frame, = advance(world)["frames"]
        samples = frame.measurements[0].iq
        expected = samples.copy()
        self.assertTrue(np.shares_memory(samples, frame.measurements[0].iq))
        self.assertFalse(samples.flags.writeable)
        with self.assertRaises(ValueError):
            samples.setflags(write=True)
        del frame
        advance(world, 50)
        world.reset()
        del world
        gc.collect()
        np.testing.assert_array_equal(samples, expected)

    def test_cpp_blocks_drive_mode_estimates_without_labels(self):
        for index, mode in enumerate(MODES):
            with self.subTest(mode=mode):
                world = single_emitter(mode, signal_power=1)
                obs = advance(world, 60)
                blocks = []
                for f in obs["frames"]:
                    m, = f.measurements
                    self.assertIsNone(m.signal_class)
                    self.assertTrue(m.signal_sampled)
                    self.assertEqual(m.iq_sample_rate_hz, SAMPLE_RATE_HZ)
                    self.assertFalse(hasattr(m, "mode"))
                    self.assertEqual(m.iq.dtype, np.complex64)
                    self.assertEqual(m.iq.shape, (SAMPLES,))
                    self.assertFalse(m.iq.flags.writeable)
                    blocks.append(m.iq)
                self.assertFalse(np.array_equal(blocks[0], blocks[1]))
                rx = IqLikelihood(signal_power=1)
                likelihood = np.array([rx.log_ratios(x, SAMPLE_RATE_HZ) for x in blocks])
                self.assertEqual(likelihood.sum(axis=0).argmax(), index)
                tracker = make_estimator()
                tracker.radars[(1, 1)] = replace(tracker.radars[(1, 1)], iq=rx)
                tracker.reset(.01)
                result = tracker.update(obs)
                np.testing.assert_allclose([f.iq_log_ratios[0] for f in result.frames], likelihood)
                self.assertEqual(result.tracks[0].mode_probabilities.argmax(), index)

    def test_zero_signal_power_erases_mode_information(self):
        baseline = advance(single_emitter("standby"), 20)
        reference = make_estimator()
        reference.reset(.01)
        expected = reference.update(baseline).tracks[0]
        for mode in MODES[1:]:
            obs = advance(single_emitter(mode, signal_power=0), 20)
            for a, b in zip(baseline["frames"], obs["frames"], strict=True):
                np.testing.assert_array_equal(a.measurements[0].iq, b.measurements[0].iq)
            estimator = make_estimator()
            estimator.reset(.01)
            got = estimator.update(obs).tracks[0]
            np.testing.assert_array_equal(got.mode_probabilities, expected.mode_probabilities)
            np.testing.assert_array_equal(got.mean, expected.mean)

    def test_likelihood_against_explicit_shift_average(self):
        # A time-domain reference checks FFT scaling and marginalization over delay.
        x = advance(single_emitter("vs"))["frames"][0].measurements[0].iq
        t = np.arange(4) - 1.5
        pulse = np.cos(np.pi * t / 4) * np.exp(1j * np.pi * t**2 / 8)
        template = np.tile(np.pad(pulse, (0, 12)), 16)
        template /= np.linalg.norm(template)
        energy = np.array([abs(np.vdot(np.roll(template, d), x))**2 for d in range(SAMPLES)])
        rx = IqLikelihood(signal_power=.2, noise_power=2.)
        rho = SAMPLES * .2 / 2
        expected = np.log(np.mean(np.exp(energy * rho / (2 * (1 + rho))))) - np.log1p(rho)
        scores = rx.log_ratios(x, SAMPLE_RATE_HZ)
        self.assertEqual(scores[0], 0)
        self.assertAlmostEqual(scores[1], expected, places=9)
        np.testing.assert_allclose(rx.log_ratios(np.roll(x, 17) * 1j, SAMPLE_RATE_HZ), scores)

    def test_input_checks_and_high_dynamic_range(self):
        rx = IqLikelihood()
        x = np.ones(SAMPLES, complex)
        for bad in (x.real, x[:-1], x * np.nan):
            with self.assertRaises(ValueError):
                rx.log_ratios(bad, SAMPLE_RATE_HZ)
        with self.assertRaises(ValueError):
            rx.log_ratios(x, SAMPLE_RATE_HZ + 1)
        with self.assertRaises(ValueError):
            IqLikelihood(noise_power=0)
        with self.assertRaises(ValueError):
            replace(make_estimator(categorical=True).radars[(1, 1)], iq=rx)
        with np.errstate(over="raise", invalid="raise"):
            estimator = make_estimator()
            estimator.reset(.01)
            result = estimator.update(advance(single_emitter("stt", 1000), 10))
            for frame in result.frames:
                self.assertAlmostEqual(frame.iq_probabilities.sum(), 1)
                self.assertAlmostEqual(frame.tracks[0].mode_probabilities.sum(), 1)
                self.assertTrue(np.isfinite(frame.association).all())

    def test_idle_and_no_echo_produce_no_iq_evidence(self):
        world = single_emitter("stt", detection=0)
        tracker = make_estimator()
        tracker.reset(.01)
        idle = tracker.update(advance(world, sample=False)).frames[0]
        missed = tracker.update(advance(world)).frames[0]
        self.assertIsNone(idle.iq_probabilities)
        self.assertEqual(missed.iq_probabilities.shape, (0, 5))
        self.assertLess(missed.tracks[0].existence_prob, idle.tracks[0].existence_prob)
        for f in (idle, missed):
            np.testing.assert_allclose(f.tracks[0].mode_probabilities, np.full(5, .2))

    def test_shuffled_iq_reproducible_and_geometry_unchanged(self):
        iq = World(SCENE, capture_truth=True)
        legacy = World(CATEGORICAL_SCENE, capture_truth=True)
        plain = World(SCENE)
        frames = advance(iq, 50)["frames"]
        old = advance(legacy, 50)["frames"]
        split = advance(plain, 13)["frames"] + advance(plain, 37)["frames"]
        self.assertEqual(plain.truth_frames(), ())
        self.assertGreater(sum(t.source_ids.count(None) for t in iq.truth_frames()), 0)
        for a, b in zip(iq.truth_frames(), legacy.truth_frames(), strict=True):
            self.assertEqual(a.source_ids, b.source_ids)
        for a, b, c in zip(frames, old, split, strict=True):
            for x, y, z in zip(a.measurements, b.measurements, c.measurements, strict=True):
                self.assertIsNone(y.iq)
                self.assertIsNone(x.signal_class)
                self.assertEqual(x.iq.size, SAMPLES)
                np.testing.assert_array_equal(x.iq, z.iq)
                for name in ("range_m", "azimuth_rad", "elevation_rad"):
                    self.assertEqual(getattr(x, name), getattr(y, name))

    def test_sqlite_recompute_without_truth(self):
        env = SimulationEnv(SCENE)
        self.addCleanup(env.close)
        tracker = make_estimator()
        _, config = env.reset()
        tracker.reset(config["dt"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "iq.sqlite"
            with ExperimentLog(path, MODES, config) as log:
                for action in (1, 0):
                    obs, _, _, _, info = env.step(action)
                    log.append(info, tracker.update(obs))
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                for table in ("entity_truth", "return_truth", "mode_changes"):
                    self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
                rows = db.execute("SELECT sample_rate_hz, samples_c64le, log_ratios, mode_probs "
                                  "FROM iq_blocks").fetchall()
                self.assertGreater(len(rows), 0)
                self.assertEqual(len(rows), db.execute("SELECT count(*) FROM measurements").fetchone()[0])
                for rate, blob, scores, probs in rows:
                    actual = IqLikelihood().log_ratios(np.frombuffer(blob, "<c8"), rate)
                    np.testing.assert_allclose(actual, json.loads(scores))
                    np.testing.assert_allclose(probabilities(actual), list(json.loads(probs).values()))


if __name__ == "__main__":
    unittest.main()
