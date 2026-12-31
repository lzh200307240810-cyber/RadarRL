import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from belief import (
    BayesianSignalEstimator, BeliefManager, MotionBelief, SignalBelief,
    StepContext, UkfJpdaMotionEstimator,
)
from env.simulation_env import SimulationEnv
from experiments.independent_devices import SCENE, make_belief_manager
from perception.baseband import IqLikelihood, MODES
from perception.belief import RadarCalibration, TargetBelief, UkfJpdaEstimator
from perception.signals import AoA, SignalObservation, SignalPerception, SignalRegion


def observation(tick, *frames):
    return {"tick": tick, "time": tick * .01, "frames": frames}


def block(tick, *, platform=1, receiver=1, episode=0, channel=7):
    return SimpleNamespace(
        tick=tick, time=tick * .01, episode_id=episode, platform_id=platform,
        receiver_id=receiver, channel_id=channel, iq=np.zeros(256, dtype=complex),
        iq_sample_rate_hz=25600,
    )


class BeliefManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = make_belief_manager()
        self.initial = self.manager.reset(.01)

    def test_independent_clocks_and_reset(self):
        env = SimulationEnv(SCENE, decision_ticks=10)
        self.addCleanup(env.close)
        env.reset(seed=42)

        def step(action):
            obs, _, _, _, info = env.step(action)
            return self.manager.update(obs, action, receiver_frames=info["receiver_frames"],
                                       episode_id=info["episode_id"])

        idle = step(0)
        self.assertIsNone(idle.tracks[0].last_update_tick)
        self.assertAlmostEqual(idle.tracks[0].mean[0], 97.8)
        self.assertEqual([s.last_update_tick for s in idle.signals], [10, 9])
        self.assertEqual([s.signal_id for s in idle.signals], ["band-7", "band-8"])
        self.assertEqual([MODES[s.mode_probabilities.argmax()] for s in idle.signals],
                         ["vs", "tws"])
        self.assertFalse(hasattr(idle.tracks[0], "mode_probabilities"))
        self.assertFalse(hasattr(idle.signals[0], "track_id"))
        self.assertFalse(hasattr(idle.signals[0], "receiver_id"))
        self.assertEqual(idle.representation.shape, (38,))
        np.testing.assert_allclose(idle.representation[[13, 20, 25, 32, 37]], [-1, 0, -1, .01, -1])
        active = step(1)
        self.assertEqual(active.tracks[0].last_update_tick, 20)
        self.assertLess(active.tracks[0].covariance[0, 0], idle.tracks[0].covariance[0, 0])
        self.assertEqual(MODES[active.signals[0].mode_probabilities.argmax()], "rws")
        self.assertEqual(step(0).tracks[0].last_update_tick, 20)
        env.reset(seed=42)
        reset = self.manager.reset(.01)
        np.testing.assert_array_equal(reset.representation, self.initial.representation)
        self.assertIsNone(reset.episode_id)
        self.assertEqual(step(0).episode_id, 1)
        for array in (idle.tracks[0].mean, idle.tracks[0].covariance,
                      idle.signals[0].mode_probabilities, idle.representation):
            self.assertFalse(array.flags.writeable)

    def test_motion_matches_geometry_filter_even_without_receiver_frames(self):
        prior = self.initial.tracks[0]
        joint = TargetBelief(prior.track_id, prior.mean, prior.covariance,
                             existence_prob=prior.existence_prob)
        radar = RadarCalibration((0, 0, 0), 1, 0, 1000)
        reference = UkfJpdaEstimator([joint], {(1, 1): radar})
        reference.reset(.01)
        env = SimulationEnv(SCENE, decision_ticks=7)
        self.addCleanup(env.close)
        env.reset(seed=42)
        for action in (1, 0, 1):
            obs = env.step(action)[0]
            expected = reference.update(obs).tracks[0]
            actual = self.manager.update(obs, action).tracks[0]
            np.testing.assert_allclose(actual.mean, expected.mean)
            np.testing.assert_allclose(actual.covariance, expected.covariance)
            self.assertAlmostEqual(actual.existence_prob, expected.existence_prob)

    def test_empty_sample_updates_existence_and_time_but_skipped_scan_does_not(self):
        def scan(tick, sampled):
            return SimpleNamespace(tick=tick, time=tick * .01, episode_id=0, platform_id=1,
                                   sensor_id=1, sampled=sampled, measurements=(),
                                   origin_m=(0., 0., 0.), sensor_to_enu=np.eye(3))

        state = self.manager.update(observation(13, scan(5, True), scan(10, False)), 1)
        track, = state.tracks
        self.assertIsInstance(track, MotionBelief)
        self.assertLess(track.existence_prob, self.initial.tracks[0].existence_prob)
        self.assertEqual(track.last_update_tick, 5)
        self.assertAlmostEqual(track.mean[0], 97 + 8 * .13)
        self.assertFalse(hasattr(track, "mode_probabilities"))

    def test_shared_bayes_prior_and_prediction_only_gaps(self):
        likelihood = Mock()
        factors = np.array([1., 2., 5., 4., 3.])
        likelihood.log_ratios.return_value = np.log(factors)
        transition = .8 * np.eye(5) + .04
        perception = SignalPerception([SignalRegion("shared", 7), SignalRegion("other", 8)],
                                      {(2, 1): likelihood, (1, 1): likelihood})
        signal = BayesianSignalEstimator(transition=transition)
        manager = BeliefManager(self.manager.motion, signal, perception=perception)
        manager.reset(.01)
        frames = (block(2), block(2, platform=2), block(5), block(5, platform=2),
                  block(6, channel=8))
        state = manager.update(observation(7), 0, receiver_frames=frames)
        first, second = state.signals
        p2 = factors**2 / (factors**2).sum()
        p5 = (p2 @ np.linalg.matrix_power(transition, 3)) * factors**2
        p5 /= p5.sum()
        np.testing.assert_allclose(first.mode_probabilities, p5 @ transition @ transition)
        np.testing.assert_allclose(second.mode_probabilities, factors / factors.sum() @ transition)
        self.assertAlmostEqual(first.signal_probability, 1 - first.mode_probabilities[0])
        gap = manager.update(observation(11), 0)
        self.assertEqual(gap.signals[0].last_update_tick, 5)
        np.testing.assert_allclose(gap.signals[0].mode_probabilities,
                                   p5 @ np.linalg.matrix_power(transition, 6))
        self.assertEqual(likelihood.log_ratios.call_count, 5)
        manager.reset(.01)
        manager.update(observation(3), 0, receiver_frames=frames[:2])
        split = manager.update(observation(11), 0, receiver_frames=frames[2:])
        np.testing.assert_allclose(split.representation, gap.representation)

    def test_invalid_streams_do_not_advance_either_branch(self):
        radar = SimpleNamespace(tick=2, time=.02, episode_id=0, platform_id=1,
                                sensor_id=1, sampled=False)
        obs = observation(5, radar)
        bad = block(2)
        bad.iq = np.zeros(255, dtype=complex)
        mistimed = block(3)
        mistimed.time = .1
        for frames in ((bad,), (mistimed,), (block(2), block(2)), (block(3), block(2)),
                       (block(6),), (block(3, episode=1),), (block(2, receiver=999),)):
            with self.assertRaises(ValueError):
                self.manager.update(obs, 0, receiver_frames=frames)
            self.assertIs(self.manager.get_belief(), self.initial)
        with self.assertRaises(ValueError):
            self.manager.update(observation(5, radar, radar), 0)
        retry = self.manager.update(obs, 0, receiver_frames=(block(2),))
        self.assertIs(self.manager.get_belief(), retry)
        with self.assertRaises(ValueError):
            self.manager.update(obs, 0)
        with self.assertRaises(ValueError):
            self.manager.update(observation(6), 0, episode_id=1)

    def test_eight_aoa_receivers_share_two_global_regions(self):
        perception = SignalPerception([
            SignalRegion("east", 7, (0., 0.), .3),
            SignalRegion("west", 7, (np.pi, 0.), .3),
        ])
        manager = make_belief_manager(perception=perception)
        initial = manager.reset(.01)
        angles = [-.02, .02, -.01, .01, np.pi - .01, -np.pi + .01, np.pi - .02, -np.pi + .02]
        reports = tuple(
            SignalObservation(0, 5, .05, 1, i, 7, aoa=AoA(az, 0., .04))
            for i, az in enumerate(angles)
        )
        state = manager.update(observation(7), 0, signal_observations=reports)
        self.assertEqual(state.representation.shape, initial.representation.shape)
        self.assertEqual(len(state.signals), 2)
        for signal, direction in zip(state.signals, ([1, 0, 0], [-1, 0, 0]), strict=True):
            np.testing.assert_allclose(signal.aoa.direction, direction, atol=1e-12)
            self.assertAlmostEqual(signal.aoa.std_rad, .02)
            self.assertEqual(signal.last_aoa_tick, 5)
            self.assertIsNone(signal.last_mode_tick)
            np.testing.assert_allclose(signal.mode_probabilities, .2)
        self.assertIsNone(state.tracks[0].last_update_tick)
        np.testing.assert_allclose(state.representation[[20, 25, 32, 37]], [-1, .02, -1, .02])
        # The same device can next report the other direction.
        moved = SignalObservation(0, 8, .08, 1, 0, 7, aoa=AoA(np.pi, .1, .03))
        later = manager.update(observation(9), 0, signal_observations=[moved])
        self.assertEqual([s.last_aoa_tick for s in later.signals], [5, 8])
        self.assertAlmostEqual(later.signals[1].aoa.elevation_rad, .1)
        manager.reset(.01)
        reverse = manager.update(observation(7), 0, signal_observations=reversed(reports))
        np.testing.assert_array_equal(reverse.representation, state.representation)

    def test_same_bearing_separates_channels_and_unlocated_evidence(self):
        perception = SignalPerception([
            SignalRegion("a", 7, (0., 0.), .2),
            SignalRegion("b", 8, (0., 0.), .2),
            SignalRegion("band", 7),
        ])
        reports = [
            SignalObservation(0, 1, .01, 1, 1, 7, aoa=AoA(2 * np.pi + .1, 0., .01)),
            SignalObservation(0, 1, .01, 1, 2, 8, aoa=AoA(-.1, 0., .01)),
            SignalObservation(0, 1, .01, 1, 3, 7, log_ratios=np.arange(5)),
        ]
        a, b, band = perception.fuse(reports)
        self.assertEqual((a.signal_id, b.signal_id, band.signal_id), ("a", "b", "band"))
        self.assertAlmostEqual(a.aoa.azimuth_rad, .1)
        self.assertAlmostEqual(b.aoa.azimuth_rad, -.1)
        self.assertIsNone(band.aoa)
        np.testing.assert_array_equal(band.log_ratios, np.arange(5))
        self.assertFalse(band.log_ratios.flags.writeable)

    def test_ambiguous_or_unmatched_angles_are_not_assigned(self):
        perception = SignalPerception([
            SignalRegion("a", 7, (0., 0.), .2),
            SignalRegion("b", 7, (.25, 0.), .2),
        ])
        manager = make_belief_manager(perception=perception)
        manager.reset(.01)
        reports = [
            SignalObservation(0, 1, .01, 1, 1, 7, aoa=AoA(.1, 0., .01)),
            SignalObservation(0, 1, .01, 1, 2, 7, aoa=AoA(2., 0., .01)),
            SignalObservation(0, 1, .01, 1, 3, 8, aoa=AoA(0., 0., .01)),
            SignalObservation(0, 1, .01, 1, 4, 7, log_ratios=np.arange(5)),
        ]
        state = manager.update(observation(2), 0, signal_observations=reports)
        self.assertTrue(all(s.last_update_tick is None for s in state.signals))

    def test_mode_and_aoa_have_independent_timestamps_and_no_double_count(self):
        perception = SignalPerception([SignalRegion("a", 7, (0., 0.), .3)],
                                      {(1, 1): IqLikelihood()})
        manager = make_belief_manager(perception=perception)
        initial = manager.reset(.01)
        frame = block(2)
        combined = perception.observe(frame, aoa=AoA(.1, 0., .01))
        with self.assertRaises(ValueError):
            manager.update(observation(2), 0, receiver_frames=[frame],
                           signal_observations=[combined])
        self.assertIs(manager.get_belief(), initial)
        other = SignalObservation(0, 2, .02, 1, 2, 7, aoa=AoA(-.1, 0., .02))
        first = manager.update(observation(2), 0, signal_observations=[combined, other])
        self.assertGreater(first.signals[0].aoa.azimuth_rad, 0)
        self.assertAlmostEqual(first.signals[0].aoa.std_rad, 1 / np.sqrt(12500))
        report = SignalObservation(0, 4, .04, 1, 2, 7, aoa=AoA(0., 0., .02))
        second = manager.update(observation(6), 0, signal_observations=[report])
        signal = second.signals[0]
        self.assertEqual((signal.last_mode_tick, signal.last_aoa_tick), (2, 4))
        predicted = first.signals[0].mode_probabilities @ np.linalg.matrix_power(
            manager.signal.transition, 4)
        np.testing.assert_allclose(signal.mode_probabilities, predicted)

    def test_pluggable_estimators_and_recurrent_fusion(self):
        motion, signal = Mock(), Mock()
        motion.reset.return_value = motion.update.return_value = self.initial.tracks
        signal.reset.return_value = signal.update.return_value = self.initial.signals

        def recurrent(previous, tracks, signals, context):
            if previous is None:
                self.assertIsNone(context.action)
                return 0.0
            return previous + context.delta_t * context.action + signals[0].signal_probability

        manager = BeliefManager(motion, signal, recurrent, perception=self.manager.perception)
        with self.assertRaises(RuntimeError):
            manager.get_belief()
        manager.reset(.01)
        radar = SimpleNamespace(tick=3, time=.03, episode_id=0, platform_id=1, sensor_id=1)
        obs = observation(4, radar)
        obs["truth"] = object()  # unrelated fields must not reach the models
        frames = (block(1),)
        manager.update(obs, 1, receiver_frames=frames)
        context = StepContext(0, 4, .01, 1)
        motion.update.assert_called_once_with(self.initial.tracks, (radar,), context)
        signal.update.assert_called_once()
        previous, evidence, actual_context = signal.update.call_args.args
        self.assertIs(previous, self.initial.signals)
        self.assertEqual(actual_context, context)
        self.assertEqual(evidence[0].signal_id, "band-7")
        self.assertEqual(evidence[0].log_ratios.shape, (5,))
        for field in ("receiver_id", "platform_id", "iq", "truth", "source_id"):
            self.assertFalse(hasattr(evidence[0], field))
        self.assertAlmostEqual(manager.update(observation(9), 0).representation, 1.64)
        self.assertEqual(manager.reset(.01).representation, 0.)

    def test_invalid_parameters_and_degenerate_posterior(self):
        for dt in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.manager.reset(dt)
        with self.assertRaises(ValueError):
            BayesianSignalEstimator(transition=np.ones((5, 5)))
        with self.assertRaises(ValueError):
            AoA(0., 0., 0.)
        with self.assertRaises(ValueError):
            SignalObservation(0, 1, .01, 1, 1, 7)
        with self.assertRaises(ValueError):
            SignalPerception([SignalRegion("a", 7), SignalRegion("a", 8)])
        with self.assertRaises(ValueError):
            MotionBelief("A", np.zeros(6), -np.eye(6))
        radar = RadarCalibration((0, 0, 0), 1, 0, 1000, iq=IqLikelihood())
        with self.assertRaises(ValueError):
            UkfJpdaMotionEstimator(self.initial.tracks, {(1, 1): radar})
        silent = SignalBelief("silent", np.array([1, 0, 0, 0, 0]))
        self.assertEqual(silent.entropy_bits, 0.)
        self.assertEqual(silent.signal_probability, 0.)
