"""Run an observation-only tracker and optionally save a separate evaluation log."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from env.simulation_env import SimulationEnv
from evaluation.experiment_log import ExperimentLog
from experiments.emitter_tracking import ACTIONS, CATEGORICAL_SCENE, SCENE, make_estimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="new SQLite experiment file")
    parser.add_argument("--capture-truth", action="store_true", help="add evaluation-only labels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--categorical", action="store_true",
                        help="use the previous categorical receiver instead of I/Q samples")
    args = parser.parse_args()
    if args.capture_truth and not args.record:
        parser.error("--capture-truth requires --record")
    scene = CATEGORICAL_SCENE if args.categorical else SCENE
    env = SimulationEnv(scene, capture_truth=args.capture_truth)
    tracker = make_estimator(categorical=args.categorical)
    try:
        _, config = env.reset(seed=args.seed)
        tracker.reset(config["dt"])
        metadata = {
            **config, "scene": scene.name, "capture_truth": args.capture_truth,
            "transition_per_tick": tracker.transition.tolist(),
        }
        receiver = tracker.radars[(1, 1)]
        if receiver.iq is not None:
            metadata.update(receiver="iq", iq_dtype="<c8", iq_profile="synthetic_v1",
                            signal_power=receiver.iq.signal_power, noise_power=receiver.iq.noise_power)
        else:
            metadata.update(receiver="categorical", signal_likelihood=receiver.likelihood.tolist(),
                            no_signal_class=receiver.no_signal_class,
                            signal_outcomes=("no_signal", *tracker.mode_names[1:]))
        output = ExperimentLog(args.record, tracker.mode_names, metadata) if args.record else nullcontext()
        print("Receiver:", metadata["receiver"])
        print("tick action track    position_m (ENU)     pos_trace   mode_p", tracker.mode_names)
        with output as log:
            for action in ACTIONS:
                obs, _, _, _, info = env.step(action)
                result = tracker.update(obs)
                for track in result.tracks:
                    print(f"{result.tick:4} {action:5} {track.track_id:>5} "
                          f"{np.round(track.mean[:3], 1)!s:>23} "
                          f"{np.trace(track.covariance[:3, :3]):9.3f} "
                          f"{np.round(track.mode_probabilities, 3)}")
                if log is not None:
                    if args.capture_truth:
                        log.append(info, result, env.truth_frames(), env.mode_changes())
                    else:
                        log.append(info, result)
        if args.record:
            print(f"Saved {args.record.resolve()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
