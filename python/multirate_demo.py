"""Sample, skip, and resume a radar without a background thread."""

from collections import Counter
from pathlib import Path

from env.simulation_env import SimulationEnv


def main():
    scene = Path(__file__).resolve().parents[1] / "scenes" / "radar_stochastic.json"
    env = SimulationEnv(scene, max_ticks=150)
    try:
        _, config = env.reset(seed=42)
        print(f"dt={config['dt']} s, seed={config['seed']}")
        for action in (1, 0, 1):
            obs, _, _, truncated, info = env.step(action)
            counts = Counter(event.name for event in info["events"])
            order = [e.name for e in info["events"] if e.tick == obs["tick"]]
            print(f"action={action} tick={obs['tick']} time={obs['time']} s "
                  f"physics={info['ticks']} channel={counts['channel']} "
                  f"sensor={counts['sensor']} belief={counts['belief']} "
                  f"decision={counts['decision']} truncated={truncated}")
            print(" -> ".join(order))
            frames = obs["frames"]
            print(f"frames={len(frames)} sampled={sum(f.sampled for f in frames)} "
                  f"returns={sum(len(f.measurements) for f in frames)}")
            for frame in frames:
                status = "skipped" if not frame.sampled else f"{len(frame.measurements)} returns"
                print(f"  tick={frame.tick:3d} radar={frame.platform_id}/{frame.sensor_id} {status}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
