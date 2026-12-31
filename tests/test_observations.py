import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from env.simulation_env import SimulationEnv
from sim_engine import EventPriority, ObservationFrame, PolarMeasurement, World


SCENES = Path(__file__).resolve().parents[1] / "scenes"
IDEAL = SCENES / "radar_geometry.json"
NOISY = SCENES / "radar_stochastic.json"


def values(frames):
    return [
        (f.tick, f.sampled, [(m.range_m, m.azimuth_rad, m.elevation_rad) for m in f.measurements])
        for f in frames
    ]


class ObservationTests(unittest.TestCase):
    def scene_with(self, sensors):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = json.loads(IDEAL.read_text(encoding="utf-8"))
        config["entities"][0]["sensors"] = sensors
        path = Path(directory.name) / "test.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_every_frame_and_truth_isolation(self):
        env = SimulationEnv(IDEAL)
        self.addCleanup(env.close)
        env.reset()
        obs, _, _, _, info = env.step(1)
        self.assertEqual(set(obs), {"tick", "time", "frames"})
        self.assertNotIn("truth", info)
        frames = obs["frames"]
        self.assertIs(frames, info["observations"])
        self.assertIsInstance(frames, tuple)
        self.assertEqual([f.tick for f in frames], list(range(5, 51, 5)))
        for f in frames:
            self.assertIsInstance(f, ObservationFrame)
            self.assertEqual((f.episode_id, f.platform_id, f.sensor_id), (0, 1, 1))
            self.assertTrue(f.sampled)
            self.assertEqual(f.time, 0.01 * f.tick)
            self.assertEqual(len(f.measurements), 2)
            east, north = f.measurements
            self.assertIsInstance(east, PolarMeasurement)
            self.assertAlmostEqual(east.range_m, 100 + 10 * f.time)
            self.assertAlmostEqual(north.azimuth_rad, math.pi / 2)
            self.assertAlmostEqual(north.elevation_rad, math.atan2(300, 200 + 10 * f.time))
            for field in ("target_id", "position", "velocity", "is_false_alarm", "truth"):
                self.assertFalse(hasattr(east, field) or hasattr(f, field))
        snapshot = env.snapshot()
        self.assertEqual(snapshot.tick, 50)
        self.assertAlmostEqual(snapshot.entities[1].position[0], 105)
        with self.assertRaises(AttributeError):
            frames[0].sampled = False
        with self.assertRaises(AttributeError):
            east.range_m = 0
        env.reset()
        following = env.step(1)[0]["frames"]
        self.assertEqual(following[0].episode_id, 1)
        self.assertEqual(values(frames), values(following))
        env.close()
        self.assertAlmostEqual(frames[0].measurements[0].range_m, 100.5)

    def test_entity_views_keep_their_original_snapshot_alive(self):
        world = World(IDEAL, capture_truth=True)
        world.advance(10)
        snapshot = world.snapshot()
        frame = world.truth_frames()[0]
        current, earlier = snapshot.entities[1], frame.entities[1]
        self.assertIs(current, snapshot.entities[1])
        self.assertIs(earlier, frame.entities[1])
        del snapshot, frame
        world.reset()
        del world
        self.assertAlmostEqual(current.position[0], 101.)
        self.assertAlmostEqual(earlier.position[0], 100.5)
        with self.assertRaises(AttributeError):
            earlier.position = (0, 0, 0)

    def test_skipped_empty_and_detected(self):
        path = self.scene_with([
            {"id": 7, "type": "radar", "enabled": True, "radar": {"detection_probability": 0}},
            {"id": 8, "type": "radar", "enabled": True},
            {"id": 9, "type": "radar", "enabled": False},
        ])
        env = SimulationEnv(path, decision_ticks=5)
        self.addCleanup(env.close)
        env.reset()
        skipped, _, _, _, info = env.step(0)
        self.assertEqual([f.sensor_id for f in skipped["frames"]], [7, 8])
        self.assertTrue(all(not f.sampled and f.measurements == () for f in skipped["frames"]))
        self.assertFalse(any(e.name == "sensor" for e in info["events"]))
        missed, detected = env.step(1)[0]["frames"]
        self.assertEqual((missed.sampled, missed.tick, missed.measurements), (True, 10, ()))
        self.assertEqual((detected.sampled, detected.tick, len(detected.measurements)), (True, 10, 2))

    def test_multiple_periods_and_order(self):
        world = World(self.scene_with([
            {"id": 3, "type": "radar", "enabled": True, "update_period_s": 0.03},
            {"id": 2, "type": "radar", "enabled": True, "update_period_s": 0.05},
        ]))
        world.schedule_once(15, "after", EventPriority.BELIEF)
        world.schedule_once(15, "before", EventPriority.CHANNEL)
        world.schedule_once(15, "manual", EventPriority.SENSOR)
        self.assertEqual(world.advance(0)["observations"], ())
        self.assertEqual(world.advance(2)["observations"], ())
        batch = world.advance(13)
        self.assertEqual([(f.tick, f.sensor_id) for f in batch["observations"]],
                         [(3, 3), (5, 2), (6, 3), (9, 3), (10, 2), (12, 3), (15, 3), (15, 2)])
        self.assertEqual([e.name for e in batch["events"] if e.tick == 15],
                         ["before", "sensor", "sensor", "manual", "after"])
        self.assertEqual(world.advance()["observations"], ())

    def test_evaluation_labels_follow_shuffled_returns(self):
        path = self.scene_with([{
            "id": 1, "type": "radar", "enabled": True, "offset_m": [0, 0, 2],
            "radar": {"false_alarms_per_scan": 4, "false_alarm_max_range_m": 10},
        }])
        env = SimulationEnv(path, capture_truth=True)
        self.addCleanup(env.close)
        env.reset(seed=123)
        self.assertEqual(env.truth_frames(), ())
        obs, _, _, _, info = env.step(1)
        truth = env.truth_frames()
        self.assertEqual(len(truth), 10)
        self.assertNotIn("truth", info)
        self.assertNotIn("source_ids", info)
        plain = World(path, seed=123)
        self.assertEqual(values(obs["frames"]), values(plain.advance(50)["observations"]))
        self.assertEqual(plain.truth_frames(), ())
        clutter = 0
        for frame, labels in zip(obs["frames"], truth, strict=True):
            self.assertFalse(hasattr(frame, "source_ids") or hasattr(frame, "entities"))
            self.assertEqual((frame.episode_id, frame.tick, frame.time, frame.platform_id, frame.sensor_id),
                             (labels.episode_id, labels.tick, labels.time, labels.platform_id, labels.sensor_id))
            positions = {e.id: e.position for e in labels.entities}
            self.assertAlmostEqual(positions[2][0], 100 + 10 * frame.time)
            self.assertEqual({i for i in labels.source_ids if i is not None}, {2, 3})
            for m, target in zip(frame.measurements, labels.source_ids, strict=True):
                if target is None:
                    clutter += 1
                    self.assertLessEqual(m.range_m, 10)
                else:
                    self.assertAlmostEqual(m.range_m, math.hypot(*positions[target]))
        self.assertGreater(clutter, 0)
        env.step(0)
        self.assertEqual([f.tick for f in env.truth_frames()], list(range(55, 101, 5)))
        self.assertTrue(all(not f.source_ids for f in env.truth_frames()))
        env.reset()
        self.assertEqual(env.truth_frames(), ())
        self.assertEqual(truth[0].tick, 5)

    def test_skip_noise_and_resume_off_boundary(self):
        env = SimulationEnv(NOISY, decision_ticks=13, sensor_ticks=7, max_ticks=37)
        self.addCleanup(env.close)
        env.reset(seed=42)
        first = env.step(1)[0]["frames"]
        idle = env.step(0)[0]["frames"]
        last, _, _, truncated, info = env.step(1)
        self.assertEqual([f.tick for f in first], [5, 10])
        self.assertEqual([f.tick for f in idle], [15, 20, 25])
        self.assertTrue(all(not f.sampled and not f.measurements for f in idle))
        self.assertTrue(truncated)
        self.assertEqual((info["ticks"], info["tick"]), (11, 37))
        self.assertEqual([f.tick for f in last["frames"]], [30, 35])
        self.assertEqual([e.tick for e in info["events"] if e.name == "sensor"], [30, 35])
        reference = World(NOISY, seed=42).advance(37)["observations"]
        self.assertEqual(values(first + last["frames"]), values(reference[:2] + reference[-2:]))

    def test_disabled_scene_has_no_synthetic_scans(self):
        env = SimulationEnv(SCENES / "multi_target.json")
        self.addCleanup(env.close)
        env.reset()
        for action in (1, 0):
            obs, _, _, _, info = env.step(action)
            self.assertEqual(obs["frames"], ())
            self.assertFalse(any(e.name == "sensor" for e in info["events"]))


if __name__ == "__main__":
    unittest.main()
