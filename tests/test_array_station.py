import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from belief import MotionBelief, StepContext, UkfJpdaMotionEstimator
from env.simulation_env import SimulationEnv
from experiments.array_station import DEVICE_ACTIONS, RADAR, SCENE, SECTORS, make_belief_manager
from perception.baseband import MODES
from perception.belief import RadarCalibration
from sim_engine import World


class ArrayStationTests(unittest.TestCase):
    def setUp(self):
        self.scene = json.loads(SCENE.read_text(encoding="utf-8"))
        self.station, self.emitter = self.scene["entities"]
        self.pd = self.station["sensors"][0]["radar"]["pulse_doppler"]

    def world(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "station.json"
            path.write_text(json.dumps(self.scene), encoding="utf-8")
            return World(path, seed=42)

    def test_one_scan_eight_receivers_one_global_signal(self):
        env = SimulationEnv(SCENE, decision_ticks=5, action_table=DEVICE_ACTIONS)
        self.addCleanup(env.close)
        _, config = env.reset(seed=42)
        manager = make_belief_manager()
        initial = manager.reset(config["dt"])
        obs, _, _, _, info = env.step(3)
        self.assertEqual(info["sample_counts"]["radars"], {RADAR: 1})
        self.assertEqual(info["sample_counts"]["receivers"], dict.fromkeys(SECTORS, 1))
        frames = info["receiver_frames"]
        frame, = obs["frames"]
        self.assertEqual(frame.radar_burst.array_shape, (4, 4))
        self.assertEqual(frame.radar_burst.iq.shape, (16, 32, 256))
        self.assertFalse(frame.radar_burst.iq.flags.writeable)
        self.assertEqual(len(frame.measurements), 1)
        self.assertTrue(all(f.iq.shape == (256,) and not f.iq.flags.writeable for f in frames))
        state = manager.update(obs, 3, receiver_frames=frames)
        signal, = state.signals
        track, = state.tracks
        self.assertLess(track.covariance.trace(), initial.tracks[0].covariance.trace())
        self.assertEqual((track.last_update_tick, signal.last_aoa_tick), (5, 5))
        self.assertEqual(MODES[signal.mode_probabilities.argmax()], "vs")
        self.assertIsNone(signal.aoa.elevation_rad)
        self.assertAlmostEqual(signal.aoa.azimuth_rad, np.arctan2(25.15, 105.2), delta=.02)
        self.assertGreater(signal.aoa.std_rad, 0.)
        self.assertEqual(state.representation.shape, (26,))

    def test_rectangular_panel_phase_and_doppler(self):
        self.pd["array"] = {"rows": 3, "columns": 5}
        self.emitter.update(position=[100, -14, 15], velocity=[-6, 0, 0])
        frame, = self.world().advance(5, schedule=DEVICE_ACTIONS[1])["observations"]
        cube = frame.radar_burst.iq.reshape(3, 5, 32, 256)
        hit, = frame.measurements
        position = np.array([99.7, -14, 15])
        distance = np.linalg.norm(position)
        self.assertAlmostEqual(hit.range_m, distance, delta=.4)
        self.assertAlmostEqual(hit.radial_velocity_mps, -6 * position[0] / distance, delta=.2)
        self.assertAlmostEqual(hit.azimuth_rad, np.arctan2(-14, 99.7), delta=.025)
        self.assertAlmostEqual(hit.elevation_rad, np.arcsin(15 / distance), delta=.025)
        # Independently reconstruct the spatial phase slopes from the received cube.
        d = round(2 * hit.range_m * frame.radar_burst.sample_rate_hz / 299792458)
        samples = cube[:, :, :, d:d + 32]
        y = np.angle(np.vdot(samples[:, :-1], samples[:, 1:])) / np.pi
        z = np.angle(np.vdot(samples[:-1], samples[1:])) / np.pi
        np.testing.assert_allclose([y, z], position[1:] / distance, atol=.035)

    def test_panel_null_and_retention_switch(self):
        default = self.world().advance(5, schedule=DEVICE_ACTIONS[1])["observations"][0]
        self.pd["retain_iq"] = False
        frame, = self.world().advance(5, schedule=DEVICE_ACTIONS[1])["observations"]
        self.assertIsNone(frame.radar_burst)
        self.assertEqual(frame.measurements[0].azimuth_rad, default.measurements[0].azimuth_rad)
        # At u_y = 0.5 the four half-wavelength columns cancel at broadside.
        self.emitter.update(position=[50 * np.sqrt(3), 50, 0], velocity=[0, 0, 0])
        frame, = self.world().advance(5, schedule=DEVICE_ACTIONS[1])["observations"]
        self.assertFalse(frame.measurements)

    def test_steering_moves_the_null_but_angles_come_from_echoes(self):
        self.pd["retain_iq"] = False
        for az, el in ((30, 0), (0, 30), (-20, 25)):
            with self.subTest(az=az, el=el):
                a, e = np.radians([az, el])
                position = [100 * np.cos(a) * np.cos(e), 100 * np.sin(a) * np.cos(e),
                            100 * np.sin(e)]
                self.emitter.update(position=position, velocity=[0, 0, 0])
                command = tuple(np.radians([az - 2, el + 3]))
                world = self.world()
                frames = world.advance(10, schedule=DEVICE_ACTIONS[1],
                                       beams={RADAR: command})["observations"]
                self.assertEqual(len(frames), 2)
                for frame in frames:
                    self.assertIsNone(frame.radar_burst)
                    beam = frame.beam
                    self.assertEqual((beam.azimuth_rad, beam.elevation_rad), command)
                    hit, = frame.measurements
                    np.testing.assert_allclose([hit.azimuth_rad, hit.elevation_rad], [a, e],
                                               atol=np.radians(.8))
                default, = world.advance(5, schedule=DEVICE_ACTIONS[1])["observations"]
                self.assertEqual((default.beam.azimuth_rad, default.beam.elevation_rad), (0, 0))
                if az == 30 or el == 30:
                    self.assertFalse(default.measurements)

    def test_two_way_pattern_matches_coherently_combined_iq(self):
        self.emitter.update(velocity=[0, 0, 0], rcs_m2=0)

        def sample(position, az=0.):
            self.emitter["position"] = position
            return self.world().advance(5, schedule=DEVICE_ACTIONS[1],
                                        beams={RADAR: (az, 0.)})["observations"][0]

        # Reuse the same thermal samples to isolate the deterministic complex echo.
        noise = sample([100, 0, 0]).radar_burst.iq
        self.emitter["rcs_m2"] = 1

        def energy(frame):
            weights = np.array(frame.beam.weights)
            self.assertAlmostEqual(np.vdot(weights, weights).real, 1.)
            iq = frame.radar_burst.iq - noise
            combined = np.einsum("m,mpn->pn", weights, iq)
            return np.vdot(combined, combined).real

        front = sample([100, 0, 0])
        reference = energy(front)
        self.assertLess(front.beam.relative_power(np.pi / 6, 0), 1e-12)
        self.assertGreater(front.beam.relative_power(np.pi / 4, 0), 0.)  # side lobe
        for angle, steer in ((30, 30), (45, 0), (180, 0), (150, 30)):
            a, b = np.radians([angle, steer])
            frame = sample([100 * np.cos(a), 100 * np.sin(a), 0], b)
            predicted = frame.beam.relative_power(a, 0)
            np.testing.assert_allclose(energy(frame) / reference, predicted, rtol=2e-4)
        self.assertAlmostEqual(front.beam.relative_power(np.pi, 0), 1e-6, places=12)
        self.assertAlmostEqual(frame.beam.relative_power(np.pi / 6, 0), .75 ** 2)

    def test_commands_are_validated_before_time_advances(self):
        world = self.world()
        for command in ((np.nan, 0), (0, np.inf), (np.pi, 0), (.9, .9)):
            with self.assertRaises(ValueError):
                world.advance(5, beams={RADAR: command})
        for args in ({"schedule": DEVICE_ACTIONS[2]}, {"sample_sensors": False}):
            with self.assertRaises(ValueError):
                world.advance(5, beams={RADAR: (0, 0)}, **args)
        with self.assertRaises(ValueError):
            world.advance(5, beams={(1, 99): (0, 0)})
        self.assertEqual(world.tick, 0)
        frame, = world.advance(5, beams={RADAR: (np.pi / 3, 0)})["observations"]
        self.assertAlmostEqual(frame.beam.max_scan_rad, np.pi / 3)
        self.pd["array"]["max_scan_rad"] = .3
        with self.assertRaises(ValueError):
            self.world().advance(5, beams={RADAR: (.31, 0)})
        mount = self.station["sensors"][0]
        mount["enabled"] = False
        with self.assertRaises(ValueError):
            self.world().advance(5, beams={RADAR: (.1, 0)})
        mount["enabled"] = True
        del self.pd["array"]
        for radar in ({"pulse_doppler": self.pd}, {}):
            mount["radar"] = radar
            with self.assertRaises(ValueError):
                self.world().advance(5, beams={RADAR: (.1, 0)})

    def test_steering_is_independent_of_passive_receivers(self):
        env = SimulationEnv(SCENE, decision_ticks=5, action_table=DEVICE_ACTIONS)
        self.addCleanup(env.close)
        env.reset(seed=42)
        commands = {RADAR: (.3, -.1)}
        obs, _, _, _, info = env.step(3, beams=commands)
        self.assertEqual(info["beams"], commands)
        self.assertEqual(obs["frames"][0].beam.azimuth_rad, .3)
        baseline = self.world().advance(5, schedule=DEVICE_ACTIONS[3])
        self.assertEqual(len(info["receiver_frames"]), 8)
        for actual, expected in zip(info["receiver_frames"], baseline["receiver_frames"]):
            np.testing.assert_array_equal(actual.iq, expected.iq)
        self.assertIsNone(env.step(2)[0]["frames"][0].beam)

    def test_misses_follow_each_predicted_track_in_local_coordinates(self):
        self.station["attitude"] = [0, 0, np.pi / 2]
        self.emitter["rcs_m2"] = 0
        self.pd["retain_iq"] = False

        def track(name, x, y, variance=1e-8):
            # Local +X points north, +Y points west.
            return MotionBelief(name, np.array([-y, x, 0, 0, 0, 0]), np.eye(6) * variance, .8)

        tracks = (track("forward", 100, 0), track("side", 50 * np.sqrt(3), 50),
                  track("spread", 100, 0, 400), track("rear", -100, 0),
                  track("near", 10, 0), track("far", 400, 0))
        radar = RadarCalibration((.2, .012, .012), .9, .01, 340)
        motion = UkfJpdaMotionEstimator(tracks, {RADAR: radar}, acceleration_psd=0)
        for az, illuminated, null in ((0, 0, 1), (np.pi / 6, 1, 0)):
            frames = self.world().advance(5, beams={RADAR: (az, 0)})["observations"]
            self.assertFalse(frames[0].measurements)
            result = motion.update(tracks, frames, StepContext(0, 5, .01, 1))
            self.assertLess(result[illuminated].existence_prob, .8)
            self.assertEqual(result[illuminated].last_update_tick, 5)
            for i in (null, 3, 4, 5):
                self.assertEqual(result[i].existence_prob, .8)
                self.assertIsNone(result[i].last_update_tick)
            if az == 0:
                self.assertLess(result[0].existence_prob, result[2].existence_prob)
                self.assertLess(result[2].existence_prob, .8)

    def test_full_circle_with_platform_yaw_and_sector_wrap(self):
        self.station["attitude"] = [0, 0, .4]
        self.emitter["velocity"] = [0, 0, 0]
        for i in range(8):
            angle = .4 + (i + .4) * np.pi / 4
            self.emitter["position"] = [100 * np.cos(angle), 100 * np.sin(angle), 5]
            manager = make_belief_manager()
            manager.reset(.01)
            batch = self.world().advance(5, schedule=DEVICE_ACTIONS[2])
            frames = batch["receiver_frames"]
            self.assertFalse(batch["observations"][0].sampled)
            strongest = max(frames, key=lambda f: np.linalg.norm(f.iq))
            self.assertEqual(strongest.receiver_id, i + 1)
            state = manager.update({"tick": 5, "time": .05, "frames": ()}, 2,
                                   receiver_frames=reversed(frames))
            signal, = state.signals
            error = np.angle(np.exp(1j * (signal.aoa.azimuth_rad - angle)))
            self.assertAlmostEqual(error, 0., delta=.025)
            self.assertIsNone(state.tracks[0].last_update_tick)
            pair = self.world().advance(5, schedule=DEVICE_ACTIONS[12 + i])["receiver_frames"]
            self.assertEqual({f.receiver_id for f in pair}, {i + 1, (i + 1) % 8 + 1})
            for f in pair:
                np.testing.assert_array_equal(f.iq, frames[f.receiver_id - 1].iq)
            manager.reset(.01)
            state = manager.update({"tick": 5, "time": .05, "frames": ()}, 12 + i,
                                   receiver_frames=pair)
            error = np.angle(np.exp(1j * (state.signals[0].aoa.azimuth_rad - angle)))
            self.assertAlmostEqual(error, 0., delta=.035)

    def test_partial_schedule_silence_and_time_boundaries(self):
        env = SimulationEnv(SCENE, decision_ticks=5, action_table=DEVICE_ACTIONS)
        self.addCleanup(env.close)
        env.reset(seed=42)
        manager = make_belief_manager()
        manager.reset(.01)
        for action, mode_tick, bearing_tick in (
            (4, 5, None), (12, 10, 10), (8, 10, 10), (2, 20, 20),
            (1, 20, 20), (3, 30, 20), (0, 30, 20), (2, 40, 40),
        ):
            obs, _, _, _, info = env.step(action)
            state = manager.update(obs, action, receiver_frames=info["receiver_frames"])
            signal, = state.signals
            self.assertEqual((signal.last_mode_tick, signal.last_aoa_tick), (mode_tick, bearing_tick))
            if mode_tick == 30:
                self.assertEqual(MODES[signal.mode_probabilities.argmax()], "standby")
        self.assertEqual(MODES[signal.mode_probabilities.argmax()], "tws")

    def test_multi_tick_rejects_duplicates_and_reuses_one_mode_observation(self):
        frames = self.world().advance(10, schedule=DEVICE_ACTIONS[2])["receiver_frames"]
        manager = make_belief_manager()
        initial = manager.reset(.01)
        obs = {"tick": 10, "time": .1, "frames": ()}
        with self.assertRaises(ValueError):
            manager.update(obs, 2, receiver_frames=(frames[0], *frames))
        self.assertIs(manager.get_belief(), initial)
        readings = [manager.perception.observe(f) for f in frames]
        evidence = manager.perception.fuse(readings)
        self.assertEqual([e.tick for e in evidence], [5, 10])
        np.testing.assert_array_equal(evidence[0].log_ratios,
                                      max(readings[:8], key=lambda r: r.snr).log_ratios)
        self.assertEqual(manager.update(obs, 2, receiver_frames=frames).signals[0].last_aoa_tick, 10)

    def test_invalid_panel_and_receiver_pattern(self):
        for field, value in (("max_scan_rad", np.pi / 2), ("element_power_exponent", 0),
                             ("front_to_back_db", -1)):
            self.pd["array"] = {"rows": 4, "columns": 4, field: value}
            with self.assertRaises(RuntimeError):
                self.world()
        for array in (None, {}, {"rows": 1, "columns": 4}, {"rows": 4, "columns": 17}):
            self.pd["array"] = array
            with self.assertRaises(RuntimeError):
                self.world()
        self.pd["array"] = {"rows": 4, "columns": 4}
        self.station["receivers"][0]["pattern"] = "unknown"
        with self.assertRaises(RuntimeError):
            self.world()
