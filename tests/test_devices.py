import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from env.simulation_env import SimulationEnv
from experiments.independent_devices import DEVICE_ACTIONS, make_belief_manager
from perception.baseband import IqLikelihood
from perception.signals import SignalPerception, SignalRegion
from sim_engine import DeviceSchedule, EventPriority, ReceiverFrame, World


SCENE = Path(__file__).resolve().parents[1] / "scenes" / "independent_devices.json"


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.scene = json.loads(SCENE.read_text(encoding="utf-8"))
        self.station, self.source = self.scene["entities"]

    def world(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "devices.json"
            path.write_text(json.dumps(self.scene), encoding="utf-8")
            return World(path)

    def test_independent_cadence_during_radar_idle(self):
        env = SimulationEnv(SCENE, decision_ticks=10)
        self.addCleanup(env.close)
        env.reset()
        station, source = env.snapshot().entities
        self.assertEqual((station.receiver_count, source.transmitter_count), (2, 2))
        obs, _, _, _, info = env.step(0)
        self.assertEqual([f.sampled for f in obs["frames"]], [False, False])
        frames = info["receiver_frames"]
        self.assertEqual([(f.tick, f.receiver_id) for f in frames],
                         [(2, 1), (3, 2), (4, 1), (6, 1), (6, 2), (8, 1), (9, 2), (10, 1)])
        self.assertEqual([e.name for e in info["events"] if e.tick == 10],
                         ["channel", "receiver", "belief", "decision"])
        f = frames[0]
        self.assertIsInstance(f, ReceiverFrame)
        self.assertEqual((f.episode_id, f.time, f.platform_id, f.channel_id), (0, .02, 1, 7))
        self.assertEqual((f.iq.dtype, f.iq.shape, f.iq_sample_rate_hz), (np.complex64, (256,), 25600))
        for field in ("source_id", "transmitter_id", "mode", "doppler_hz", "emitter_modes"):
            self.assertFalse(hasattr(f, field))
        samples = f.iq
        with self.assertRaises(ValueError):
            samples.setflags(write=True)
        expected = samples.copy()
        del frames, f, info
        env.reset()
        active = env.step(1)[4]["receiver_frames"]
        self.assertEqual(active[0].episode_id, 1)
        np.testing.assert_array_equal(samples, expected)
        np.testing.assert_array_equal(active[0].iq, expected)

    def test_transmitter_holds_mode_until_due_before_receiver(self):
        self.station["sensors"] = []
        signal = self.world().advance(10)["receiver_frames"]
        self.source["transmitters"][0]["enabled"] = False
        baseline = self.world().advance(10)["receiver_frames"]
        # The requested change at tick 5 is applied at tick 8. Channel 8 is isolated.
        changed = [(a.tick, a.receiver_id) for a, b in zip(signal, baseline, strict=True)
                   if not np.array_equal(a.iq, b.iq)]
        self.assertEqual(changed, [(8, 1), (10, 1)])
        self.source["transmitters"][1]["enabled"] = False
        noise = self.world().advance(10)["receiver_frames"]
        self.assertFalse(np.array_equal(signal[1].iq, noise[1].iq))

    def test_schedule_preserves_deadlines_seed_transmitters_and_truth(self):
        world = World(SCENE, seed=42, capture_truth=True)
        reference = World(SCENE, seed=42).advance(31)
        iq = {(f.tick, f.receiver_id): f.iq for f in reference["receiver_frames"]}
        idle = world.advance(11, schedule=DeviceSchedule())
        self.assertEqual(idle["receiver_frames"], ())
        self.assertEqual(idle["events"], [])
        self.assertEqual([f.tick for f in idle["observations"]], [5, 10])
        self.assertTrue(all(not f.sampled for f in idle["observations"]))
        self.assertEqual([f.tick for f in world.truth_frames()], [5, 10])
        self.assertEqual([m.tick for m in world.mode_changes()], [0, 5])

        rx_only = world.advance(8, schedule=DeviceSchedule(receivers=[(1, 1)]))
        self.assertEqual([(f.tick, f.receiver_id) for f in rx_only["receiver_frames"]],
                         [(12, 1), (14, 1), (16, 1), (18, 1)])
        self.assertEqual([e.name for e in rx_only["events"]], ["receiver"] * 4)
        # No schedule on the next call restores all devices on their original grids.
        resumed = world.advance(12)
        self.assertEqual([f.tick for f in resumed["observations"]], [20, 25, 30])
        self.assertEqual([(f.tick, f.receiver_id) for f in resumed["receiver_frames"]],
                         [key for key in iq if key[0] > 19])
        for frame in rx_only["receiver_frames"] + resumed["receiver_frames"]:
            np.testing.assert_array_equal(frame.iq, iq[frame.tick, frame.receiver_id])
        self.assertEqual([e.name for e in resumed["events"] if e.tick == 30],
                         ["sensor", "receiver", "receiver"])

    def test_schedule_errors_leave_interval_available_for_retry(self):
        with self.assertRaises(ValueError):
            DeviceSchedule(receivers=[(1, 2), (1, 2)])
        with self.assertRaises(ValueError):
            SimulationEnv(SCENE, action_table=[])
        with self.assertRaises(TypeError):
            SimulationEnv(SCENE, action_table=[None])
        plan = DeviceSchedule(radars=[(1, 1)], receivers=[(1, 2)])
        self.assertEqual((plan.radars, plan.receivers), (((1, 1),), ((1, 2),)))
        with self.assertRaises(AttributeError):
            plan.receivers = ()
        world = World(SCENE)
        with self.assertRaises(ValueError):
            world.advance(10, sample_sensors=False, schedule=plan)
        self.assertEqual(world.tick, 0)
        env = SimulationEnv(SCENE, decision_ticks=6, max_ticks=10, action_table=[
            plan, DeviceSchedule(radars=[(1, 99)]), DeviceSchedule(receivers=[(2, 1)]),
        ])
        self.addCleanup(env.close)
        env.reset()
        for action in (-1, 1, 2, 3):
            with self.assertRaises(ValueError):
                env.step(action)
            self.assertEqual(env.snapshot().tick, 0)
        self.assertEqual(env.step(0)[0]["tick"], 6)
        _, _, _, truncated, info = env.step(0)
        self.assertTrue(truncated)
        self.assertEqual(info["ticks"], 4)
        self.assertEqual(info["sample_counts"], {"radars": {(1, 1): 1}, "receivers": {(1, 2): 1}})
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_all_actions_update_only_selected_beliefs(self):
        env = SimulationEnv(SCENE, decision_ticks=10, action_table=DEVICE_ACTIONS)
        self.addCleanup(env.close)
        manager = make_belief_manager()
        _, config = env.reset(seed=42)
        manager.reset(config["dt"])
        last = [None, None, None]
        devices = [(), (0,), (1,), (2,), (1, 2), (0, 1), (0, 2), (0, 1, 2)]
        for action, selected in enumerate(devices):
            obs, _, _, _, info = env.step(action)
            self.assertIs(info["schedule"], DEVICE_ACTIONS[action])
            self.assertEqual(info["action"], action)
            self.assertEqual(set(obs), {"tick", "time", "frames"})
            state = manager.update(obs, action, receiver_frames=info["receiver_frames"],
                                   episode_id=info["episode_id"])
            counts = info["sample_counts"]
            actual = [counts["radars"][1, 1], counts["receivers"][1, 1],
                      counts["receivers"][1, 2]]
            for i, period in enumerate((5, 2, 3)):
                expected = 0
                if i in selected:
                    expected = state.tick // period - info["start_tick"] // period
                    last[i] = state.tick - state.tick % period
                self.assertEqual(actual[i], expected)
            self.assertEqual([t.last_update_tick for t in (*state.tracks, *state.signals)], last)
        env.reset(seed=42)
        self.assertEqual(env.step(0)[4]["receiver_frames"], ())

    def test_eight_native_receivers_share_one_signal_across_schedule_changes(self):
        self.station["receivers"] = [
            dict(self.station["receivers"][0], id=i) for i in range(1, 9)
        ]
        world = self.world()
        keys = [(1, i) for i in range(1, 9)]
        perception = SignalPerception([SignalRegion("shared", 7)],
                                      {key: IqLikelihood(1e-6, 1e-6) for key in keys})
        manager = make_belief_manager(perception=perception)
        initial = manager.reset(world.dt)
        self.assertEqual(initial.representation.shape, (26,))
        for action, selected in enumerate((keys[:1], keys, keys[6:], [])):
            batch = world.advance(2, schedule=DeviceSchedule(receivers=selected))
            frames = batch["receiver_frames"]
            self.assertEqual(len(frames), len(selected))
            obs = {"tick": batch["tick"], "time": batch["time"], "frames": batch["observations"]}
            state = manager.update(obs, action, receiver_frames=frames,
                                   episode_id=batch["episode_id"])
            self.assertEqual(state.representation.shape, initial.representation.shape)
            self.assertEqual(len(state.signals), 1)
            self.assertEqual(state.signals[0].last_mode_tick, min(6, batch["tick"]))
            self.assertIsNone(state.signals[0].aoa)

    def test_one_noise_draw_per_receiver_and_no_self_reception(self):
        self.station["receivers"] = [{"id": 10, "noise_power": 0.25}]
        self.source["emitter_modes"] = [{"tick": 0, "mode": "vs"}]

        def block(*transmitters):
            self.source["transmitters"] = list(transmitters)
            return self.world().advance(5)["receiver_frames"][0].iq

        a = {"id": 1, "signal_power": 1.0}
        b = {"id": 2, "signal_power": 2.0}
        noise = block()
        self.station["transmitters"] = [{**a, "emitter_modes": self.source["emitter_modes"]}]
        np.testing.assert_array_equal(block(), noise)
        both = block(a, b)
        np.testing.assert_allclose(both, block(a) + block(b) - noise, atol=1e-6)
        np.testing.assert_array_equal(block(b, a), both)

    def test_mount_pose_and_gain_precede_receiver_noise(self):
        self.source["velocity"] = [0, 0, 0]
        self.source["emitter_modes"] = [{"tick": 0, "mode": "vs"}]
        tx = self.source["transmitters"][0]
        rx = self.station["receivers"][0]

        def block():
            return self.world().advance(2)["receiver_frames"][0].iq

        tx["enabled"] = False
        background = block()
        tx["enabled"] = True
        received = block()
        self.assertFalse(np.array_equal(background, received))
        # With the two phase centers level, a tilted dipole can null this link.
        for mount in (tx, rx):
            mount["attitude"] = [0, np.pi / 2, 0]
            np.testing.assert_array_equal(block(), background)
            del mount["attitude"]
        rx["peak_gain_dbi"] = 10 * np.log10(6.0)
        np.testing.assert_allclose(block() - background, 2 * (received - background), atol=1e-8)

    def test_seed_split_and_event_order(self):
        world = World(SCENE, seed=57, capture_truth=True)
        world.schedule_once(10, "before", EventPriority.CHANNEL)
        world.schedule_once(10, "after", EventPriority.BELIEF)
        batch = world.advance(30)
        self.assertEqual([e.name for e in batch["events"] if e.tick == 10],
                         ["before", "sensor", "receiver", "after"])
        self.assertEqual(len(world.truth_frames()), len(batch["observations"]))
        world.reset()
        self.assertEqual(world.pending_event_count, 5)
        self.assertEqual(world.advance(0)["receiver_frames"], ())
        split = world.advance(7)["receiver_frames"] + world.advance(23)["receiver_frames"]
        for a, b in zip(batch["receiver_frames"], split, strict=True):
            self.assertEqual((a.tick, a.receiver_id), (b.tick, b.receiver_id))
            np.testing.assert_array_equal(a.iq, b.iq)
        world.reset(seed=58)
        self.assertFalse(np.array_equal(world.advance(2)["receiver_frames"][0].iq, split[0].iq))

    def test_rejects_bad_mounts(self):
        for key, value in (
            ("receivers", [{"id": 1}, {"id": 1}]),
            ("receivers", [{"enabled": 1}]),
            ("receivers", [{"noise_power": 0}]),
            ("transmitters", [{"carrier_hz": -1}]),
            ("transmitters", [{"emitter_modes": [{"tick": 0, "mode": "unknown"}]}]),
        ):
            with self.subTest(key=key, value=value):
                self.station[key] = value
                with self.assertRaisesRegex(RuntimeError, key):
                    self.world()
                del self.station[key]
        self.station["receivers"] = [{"update_period_s": 0.015}]
        with self.assertRaisesRegex(ValueError, "integer multiple"):
            self.world()


if __name__ == "__main__":
    unittest.main()
