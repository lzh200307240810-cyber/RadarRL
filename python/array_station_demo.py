"""Drive one active panel and a ring of eight passive receivers without reading truth."""

from math import degrees, radians

from env.simulation_env import SimulationEnv
from experiments.array_station import DEVICE_ACTIONS, RADAR, SCENE, make_belief_manager
from perception.baseband import MODES


def main():
    env = SimulationEnv(SCENE, decision_ticks=5, action_table=DEVICE_ACTIONS)
    manager = make_belief_manager()
    try:
        _, config = env.reset(seed=42)
        manager.reset(config["dt"])
        print("tick  action  scans  RX  beam az/el (deg)  measured az/el (deg)  passive az (deg)  mode")
        # Each command lasts one decision interval. Angles here are in degrees.
        plan = ((3, (0, 0)), (4, None), (12, None), (2, None),
                (1, (-40, 15)), (3, (12, 6)), (0, None), (3, (15, 0)))
        for action, pointing in plan:
            commands = None
            if pointing is not None:
                az, el = pointing
                commands = {RADAR: (radians(az), radians(el))}
            obs, _, _, _, info = env.step(action, beams=commands)
            frames = info["receiver_frames"]
            state = manager.update(obs, action, receiver_frames=frames, episode_id=info["episode_id"])
            signal, = state.signals
            beam = obs["frames"][0].beam
            commanded = (f"{degrees(beam.azimuth_rad):.1f}/{degrees(beam.elevation_rad):.1f}"
                         if beam is not None else "-")
            active = ", ".join(f"{degrees(m.azimuth_rad):.2f}/{degrees(m.elevation_rad):.2f}"
                               for f in obs["frames"] for m in f.measurements)
            passive = (f"{degrees(signal.aoa.azimuth_rad):.2f}"
                       if signal.last_aoa_tick == state.tick else "-")
            mode = (MODES[signal.mode_probabilities.argmax()]
                    if signal.last_mode_tick == state.tick else "-")
            scans = info["sample_counts"]["radars"][RADAR]
            print(f"{state.tick:4} {action:7} {scans:6} {len(frames):3}  "
                  f"{commanded:>16}  {active or '-':>20}  {passive:>16}  {mode}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
