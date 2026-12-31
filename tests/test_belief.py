import itertools
import json
import math
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from env.simulation_env import SimulationEnv
from evaluation.experiment_log import ExperimentLog
from experiments.emitter_tracking import ACTIONS, CATEGORICAL_SCENE as SCENE, make_estimator
from perception.baseband import MODES
from perception.belief import RadarCalibration, TargetBelief, UkfJpdaEstimator
from perception.jpda import marginals
from sim_engine import World


def tracker(position=(100, 0, 0), existence=0.8):
    prior = TargetBelief("T", [*position, 0, 0, 0], np.eye(6), [0.5, 0.5], existence)
    calibration = RadarCalibration((1, .01, .01), .8, 1, 800, [[.9, .1], [.1, .9]])
    estimator = UkfJpdaEstimator([prior], {(1, 1): calibration}, mode_names=("x", "y"))
    estimator.reset(.01)
    return estimator


def observation(tick, sampled=True, azimuth=None, signal=None, episode=0, rotation=None,
                signal_sampled=False):
    measurements = () if azimuth is None else (
        SimpleNamespace(range_m=100, azimuth_rad=azimuth, elevation_rad=0,
                        signal_sampled=signal_sampled or signal is not None, signal_class=signal),
    )
    frame = SimpleNamespace(
        episode_id=episode, tick=tick, time=tick * .01, platform_id=1, sensor_id=1,
        sampled=sampled, origin_m=(0, 0, 0), measurements=measurements,
        sensor_to_enu=np.eye(3) if rotation is None else rotation,
    )
    return {"tick": tick, "time": frame.time, "frames": (frame,)}


class FilterTests(unittest.TestCase):
    def test_single_track_marginals_include_miss_and_ignore_gated_hits(self):
        odds = np.array([[np.log(2), -np.inf, np.log(5)]])
        np.testing.assert_allclose(marginals(odds), [[1 / 8, 2 / 8, 0, 5 / 8]])
        np.testing.assert_array_equal(marginals(np.array([[-np.inf]])), [[1., 0.]])
        np.testing.assert_array_equal(marginals(np.array([[1000., 1000.]])), [[0., .5, .5]])
        np.testing.assert_array_equal(marginals(np.empty((2, 0))), [[1.], [1.]])

    def test_geometry_hit_only_advances_the_mode_prior(self):
        prior = TargetBelief("T", [100, 0, 0, 0, 0, 0], np.eye(6), [1., 0.])
        radar = RadarCalibration((1, .01, .01), .9, 1, 800)
        transition = np.array([[.8, .2], [.1, .9]])
        tracker = UkfJpdaEstimator([prior], {(1, 1): radar}, mode_names=("x", "y"),
                                   transition=transition)
        tracker.reset(.01)
        step = tracker.update(observation(5, azimuth=0, signal=1))
        self.assertGreater(step.frames[0].association[0, 1], .99)
        np.testing.assert_allclose(step.tracks[0].mode_probabilities,
                                   prior.mode_probabilities @ np.linalg.matrix_power(transition, 5))

    def test_silence_is_evidence_only_when_sampled(self):
        def posterior(**kwargs):
            estimator = make_estimator(categorical=True)
            estimator.reset(.01)
            return estimator.update(observation(5, **kwargs)).tracks[0].mode_probabilities

        # No echo, no receiver and an idle scan all leave a uniform prior unchanged.
        for kwargs in ({}, {"azimuth": 0}, {"sampled": False}):
            np.testing.assert_allclose(posterior(**kwargs), np.full(5, .2))
        silent = posterior(azimuth=0, signal_sampled=True)
        np.testing.assert_allclose(silent, np.array([1, .1, .1, .1, .1]) / 1.4, atol=1e-4)
        self.assertLess(silent[0], 1.)
        for label in range(1, 5):
            p = posterior(azimuth=0, signal=label)
            self.assertEqual(p.argmax(), label)
            if label == 2:
                self.assertGreater(p[3], .2)  # RWS evidence also supports TWS.
            if label == 3:
                self.assertGreater(p[2], .2)
        with self.assertRaises(ValueError):
            posterior(azimuth=0, signal=0)
        with self.assertRaises(ValueError):
            replace(make_estimator(categorical=True).radars[(1, 1)], no_signal_class=5)

    def test_jpda_against_exhaustive_joint_assignments(self):
        odds = np.array([[2., 4., 0.], [3., .25, .5], [.5, 0., 5.]])
        expected = np.zeros((3, 4))
        for choices in itertools.product(range(4), repeat=3):
            assigned = [i for i in choices if i]
            if len(set(assigned)) != len(assigned):
                continue
            weight = math.prod(odds[i, j - 1] for i, j in enumerate(choices) if j)
            for i, j in enumerate(choices):
                expected[i, j] += weight
        expected /= expected.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            actual = marginals(np.log(odds))
        np.testing.assert_allclose(actual, expected)
        self.assertTrue((actual[:, 1:].sum(axis=0) <= 1 + 1e-12).all())
        ambiguous = marginals(np.array([[1000.], [1000.]]))
        np.testing.assert_allclose(ambiguous[:, 1], [.5, .5])

    def test_skipped_missed_and_gated_out(self):
        skipped = tracker().update(observation(5, sampled=False)).frames[0]
        missed = tracker().update(observation(5)).frames[0]
        outside = tracker().update(observation(5, azimuth=math.pi, signal=0)).frames[0]
        self.assertIsNone(skipped.association)
        self.assertEqual(skipped.tracks[0].existence_prob, .8)
        self.assertLess(missed.tracks[0].existence_prob, .8)
        self.assertEqual(missed.tracks[0].existence_prob, outside.tracks[0].existence_prob)
        np.testing.assert_allclose(missed.association, [[1.]])
        np.testing.assert_allclose(outside.association, [[1., 0.]])
        np.testing.assert_allclose(outside.tracks[0].mode_probabilities, [.5, .5])

    def test_mode_evidence_and_geometry(self):
        hit = tracker().update(observation(5, azimuth=0, signal=1)).tracks[0]
        np.testing.assert_allclose(hit.mode_probabilities, [.1, .9], atol=1e-5)
        absent = tracker().update(observation(5, azimuth=0)).tracks[0]
        np.testing.assert_allclose(absent.mode_probabilities, [.5, .5])
        wrapped = tracker((-100, .1, 0)).update(observation(5, azimuth=-math.pi + .002))
        self.assertGreater(wrapped.frames[0].association[0, 1], .99)
        turned = tracker((0, 100, 0)).update(observation(
            5, azimuth=0, rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        ))
        self.assertGreater(turned.frames[0].association[0, 1], .99)

    def test_no_observation_tail_and_lifecycle(self):
        estimate = tracker()
        idle = estimate.update({"tick": 11, "time": .11, "frames": ()})
        self.assertEqual(idle.tick, 11)
        self.assertEqual(idle.frames, ())
        self.assertGreater(idle.tracks[0].covariance[0, 0], 1.)
        with self.assertRaises(ValueError):
            estimate.update(observation(10))
        estimate.update(observation(15))
        with self.assertRaises(ValueError):
            estimate.update(observation(20, episode=1))
        estimate.reset(.01)
        estimate.update(observation(5, episode=1))
        with self.assertRaises(ValueError):
            idle.tracks[0].mean[0] = 99


class IntegrationTests(unittest.TestCase):
    def test_demo_records_receiver_metadata_for_both_backends(self):
        demo = Path(__file__).resolve().parents[1] / "python" / "belief_demo.py"
        for receiver, flags in (("iq", []), ("categorical", ["--categorical"])):
            with self.subTest(receiver=receiver), TemporaryDirectory() as directory:
                path = Path(directory) / "demo.sqlite"
                subprocess.run(
                    [sys.executable, demo, *flags, "--record", path],
                    check=True, timeout=15, stdout=subprocess.DEVNULL,
                )
                with closing(sqlite3.connect(path)) as db:
                    metadata = dict(db.execute("SELECT key, value FROM metadata"))
                    self.assertEqual(json.loads(metadata["receiver"]), receiver)
                    self.assertEqual(db.execute("SELECT count(*) FROM decisions").fetchone()[0],
                                     len(ACTIONS))
                    if receiver == "categorical":
                        self.assertEqual(json.loads(metadata["signal_outcomes"]),
                                         ["no_signal", *MODES[1:]])

    def test_demo_calibration_matches_simulator(self):
        radar = json.loads(SCENE.read_text(encoding="utf-8"))["entities"][0]["sensors"][0]["radar"]
        estimator = make_estimator(categorical=True)
        calibration = estimator.radars[(1, 1)]
        self.assertEqual(estimator.mode_names, ("standby", "vs", "rws", "tws", "stt"))
        self.assertEqual(set(radar["mode_receiver"]), set(MODES))
        self.assertEqual(radar["no_signal_class"], calibration.no_signal_class)
        np.testing.assert_array_equal(calibration.likelihood,
                                      [radar["mode_receiver"][name] for name in MODES])
        np.testing.assert_allclose(estimator.transition.sum(axis=1), 1)

    def test_signal_uses_current_mode_but_carries_only_a_class(self):
        scene = json.loads(SCENE.read_text(encoding="utf-8"))
        radar = scene["entities"][0]["sensors"][0]["radar"]
        radar.update(detection_probability=1, false_alarms_per_scan=0,
                     mode_receiver=dict(zip(MODES, np.eye(5).tolist())))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(scene), encoding="utf-8")
            world = World(path)
            frames = world.advance(400)["observations"]
            self.assertTrue(all(m.signal_sampled for f in frames for m in f.measurements))
            received = {f.tick: [m.signal_class for m in f.measurements] for f in frames}
            self.assertEqual(received[120], [None, 3])
            self.assertEqual(received[125], [1, 3])
            self.assertEqual(received[200], [1, None])
            self.assertEqual(received[205], [2, None])
            self.assertEqual(received[300], [3, 1])
            self.assertEqual(received[400], [4, 2])

            # Without a reserved outcome, class zero remains an ordinary label.
            del radar["no_signal_class"]
            path.write_text(json.dumps(scene), encoding="utf-8")
            legacy = World(path).advance(5)["observations"][0]
            self.assertEqual(legacy.measurements[0].signal_class, 0)

    def test_change_between_scans_is_evaluation_only(self):
        scene = json.loads(SCENE.read_text(encoding="utf-8"))
        scene["entities"][1]["emitter_modes"][1]["tick"] = 7
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(scene), encoding="utf-8")
            captured, plain = World(path, capture_truth=True), World(path)

            def changes():
                return [(c.tick, c.entity_id, c.mode) for c in captured.mode_changes()]

            self.assertEqual(captured.advance(4, sample_sensors=False)["observations"], ())
            self.assertEqual(changes(), [(0, 2, "standby"), (0, 3, "rws")])
            batch = captured.advance(4, sample_sensors=False)
            self.assertNotIn("mode_changes", batch)
            self.assertEqual(captured.truth_frames()[0].emitter_modes[2], "standby")
            self.assertEqual(changes(), [(7, 2, "vs")])
            plain.advance(8, sample_sensors=False)
            self.assertEqual(plain.mode_changes(), ())
            captured.advance(2)
            self.assertEqual(captured.truth_frames()[0].emitter_modes[2], "vs")
            self.assertEqual(changes(), [])
            captured.reset()
            self.assertEqual(changes(), [])

    def test_dropout_recovery_and_truth_independence(self):
        env = SimulationEnv(SCENE, capture_truth=True)
        plain = SimulationEnv(SCENE)
        self.addCleanup(env.close)
        self.addCleanup(plain.close)
        a, b = make_estimator(categorical=True), make_estimator(categorical=True)
        for instance, estimator in ((env, a), (plain, b)):
            _, config = instance.reset(seed=42)
            estimator.reset(config["dt"])
        uncertainty = []
        for action in ACTIONS:
            obs, _, _, _, info = env.step(action)
            result = a.update(obs)
            reference = b.update(plain.step(action)[0])
            self.assertEqual(len(result.frames), 10)
            self.assertNotIn("emitter_modes", info)
            self.assertTrue(all(not hasattr(f, "emitter_modes") for f in obs["frames"]))
            self.assertTrue(all(not hasattr(m, "mode") for f in obs["frames"] for m in f.measurements))
            uncertainty.append(np.trace(result.tracks[0].covariance[:3, :3]))
            for x, y in zip(result.tracks, reference.tracks, strict=True):
                np.testing.assert_array_equal(x.mean, y.mean)
                np.testing.assert_array_equal(x.mode_probabilities, y.mode_probabilities)
                self.assertAlmostEqual(x.mode_probabilities.sum(), 1)
                self.assertGreater(np.linalg.eigvalsh(x.covariance).min(), 0)
            if not action:
                self.assertEqual(env.truth_frames()[3].emitter_modes[2], "standby")
                self.assertEqual(env.truth_frames()[4].emitter_modes[2], "vs")
                self.assertTrue(all(f.association is None for f in result.frames))
                expected = result.frames[3].tracks[0].mode_probabilities @ np.linalg.matrix_power(a.transition, 5)
                np.testing.assert_allclose(result.frames[4].tracks[0].mode_probabilities, expected)
        self.assertGreater(uncertainty[2], uncertainty[1])
        self.assertLess(uncertainty[3], uncertainty[2])
        self.assertLess(np.linalg.norm(result.tracks[0].mean[:3] - [150, 0, 0]), 6)
        self.assertLess(np.linalg.norm(result.tracks[1].mean[:3] - [0, 250, 300]), 10)

    def test_signal_channel_is_optional_and_does_not_modify_returns(self):
        old = World(SCENE.with_name("radar_stochastic.json")).advance(50)["observations"]
        new = World(SCENE).advance(50)["observations"]
        for first, second in zip(old, new, strict=True):
            np.testing.assert_allclose(second.origin_m, [0, 0, 0])
            for x, y in zip(first.measurements, second.measurements, strict=True):
                self.assertIsNone(x.signal_class)
                self.assertFalse(x.signal_sampled)
                self.assertTrue(y.signal_sampled)
                self.assertIn(y.signal_class, (None, 1, 2, 3, 4))
                self.assertEqual((x.range_m, x.azimuth_rad, x.elevation_rad),
                                 (y.range_m, y.azimuth_rad, y.elevation_rad))

    def test_sqlite_separation_and_atomicity(self):
        scene = json.loads(SCENE.read_text(encoding="utf-8"))
        scene["entities"][0]["sensors"][0]["radar"]["detection_probability"] = 1
        with TemporaryDirectory() as directory:
            scene_path = Path(directory) / "scene.json"
            scene_path.write_text(json.dumps(scene), encoding="utf-8")
            env = SimulationEnv(scene_path, capture_truth=True, decision_ticks=13)
            self.addCleanup(env.close)
            estimator = make_estimator(categorical=True)
            _, config = env.reset()
            estimator.reset(config["dt"])
            path = Path(directory) / "test.sqlite"
            with ExperimentLog(path, estimator.mode_names, config) as log:
                obs, _, _, _, info = env.step(1)
                result = estimator.update(obs)
                with self.assertRaises(ValueError):
                    log.append(info, result, env.truth_frames()[::-1])
                wrong = replace(result.frames[1], sensor_id=2)
                with self.assertRaises(ValueError):
                    log.append(info, replace(result, frames=(result.frames[0], wrong)))
                log.append(info, result, env.truth_frames(), env.mode_changes())
                obs, _, _, _, info = env.step(0)
                log.append(info, estimator.update(obs))
            with self.assertRaises(FileExistsError):
                ExperimentLog(path, estimator.mode_names, config)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(db.execute("SELECT count(*) FROM frames").fetchone()[0], 5)
                self.assertEqual(db.execute("SELECT count(*) FROM entity_truth").fetchone()[0], 6)
                self.assertEqual(db.execute("SELECT count(*) FROM mode_changes").fetchone()[0], 2)
                self.assertEqual(db.execute("SELECT count(*) FROM beliefs WHERE frame_id IS NULL").fetchone()[0], 4)
                silent = db.execute(
                    "SELECT signal_sampled, signal_class FROM measurements "
                    "JOIN return_truth USING(frame_id, ordinal) WHERE source_id='2'"
                ).fetchall()
                self.assertEqual(silent, [(1, None), (1, None)])
                modes = json.loads(db.execute("SELECT mode_probs FROM beliefs LIMIT 1").fetchone()[0])
                self.assertEqual(set(modes), set(estimator.mode_names))


if __name__ == "__main__":
    unittest.main()
