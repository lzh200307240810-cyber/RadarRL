"""Run the two asynchronous belief branches with the independent-device scene."""

import argparse

import numpy as np

from env.simulation_env import SimulationEnv
from experiments.independent_devices import (
    DEVICE_ACTIONS, RADAR, RX1, RX2, SCENE, make_belief_manager,
)
from perception.baseband import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduled", action="store_true",
                        help="run all eight device combinations in order")
    args = parser.parse_args()
    table = DEVICE_ACTIONS if args.scheduled else None
    actions = range(len(table)) if table else (0, 1, 0, 1)
    env = SimulationEnv(SCENE, decision_ticks=10, action_table=table)
    manager = make_belief_manager()
    try:
        _, config = env.reset(seed=42)
        initial = manager.reset(config["dt"])
        print(f"features={np.size(initial.representation)}  modes={MODES}")
        for action in actions:
            obs, _, _, _, info = env.step(action)
            state = manager.update(obs, action, receiver_frames=info["receiver_frames"],
                                   episode_id=info["episode_id"])
            if table:
                counts = info["sample_counts"]
                print(f"tick={state.tick}  action={action}  samples: "
                      f"radar={counts['radars'][RADAR]}  rx1={counts['receivers'][RX1]}  "
                      f"rx2={counts['receivers'][RX2]}")
            else:
                print(f"tick={state.tick}  radar={'active' if action else 'idle'}")
            for t in state.tracks:
                print(f"  track={t.track_id}  scan={t.last_update_tick}  "
                      f"position_m={np.round(t.mean[:3], 2)}  P(exists)={t.existence_prob:.3f}")
            for s in state.signals:
                print(f"  signal={s.signal_id}  block={s.last_mode_tick}  "
                      f"P(active)={s.signal_probability:.3f}  "
                      f"modes={np.round(s.mode_probabilities, 3)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
