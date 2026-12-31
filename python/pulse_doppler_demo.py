"""One scheduled active scan. All reported values come from the received burst."""

import argparse
from math import atan2, degrees, hypot
from pathlib import Path

import numpy as np

from env.simulation_env import SimulationEnv
from sim_engine import DeviceSchedule


SCENE = Path(__file__).resolve().parents[1] / "scenes" / "pulse_doppler.json"


def evaluate(env, trials):
    """Evaluate the supplied scene's well-separated reflectors after each independent scan."""
    errors = []
    usable = 0
    for seed in range(trials):
        env.reset(seed=seed)
        frame, = env.step(1)[0]["frames"]
        # Only this evaluation path reads truth. Pair peaks by range, never by entity ID.
        reference = []
        for entity in env.snapshot().entities:
            if entity.id == frame.platform_id:
                continue
            r = np.asarray(entity.position) - frame.origin_m
            v = np.asarray(entity.velocity) - frame.platform_velocity_mps
            distance = np.linalg.norm(r)
            x, y, z = r @ np.asarray(frame.sensor_to_enu)
            reference.append((distance, r @ v / distance, atan2(y, x), atan2(z, hypot(x, y))))
        peaks = sorted(frame.measurements, key=lambda m: m.range_m)
        if len(peaks) != len(reference):
            continue
        usable += 1
        for hit, (distance, speed, az, el) in zip(peaks, sorted(reference), strict=True):
            errors.append((hit.range_m - distance, hit.radial_velocity_mps - speed,
                           degrees(hit.azimuth_rad - az), degrees(hit.elevation_rad - el)))
    print(f"Scans with matching peak count: {usable}/{trials}. Evaluated peaks: {len(errors)}")
    if errors:
        print("RMSE [range m, rate m/s, az deg, el deg]:",
              np.sqrt(np.mean(np.square(errors), axis=0)).round(4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, help="compare scans with truth using seeds 0 to N-1")
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive")
    actions = (DeviceSchedule(), DeviceSchedule(radars=[(1, 1)]))
    env = SimulationEnv(SCENE, decision_ticks=5, action_table=actions)
    try:
        if args.trials is not None:
            evaluate(env, args.trials)
            return
        env.reset(seed=42)
        obs, _, _, _, info = env.step(1)
        frame, = obs["frames"]
        burst = frame.radar_burst
        print(f"tick={frame.tick}  scans={info['sample_counts']['radars'][1, 1]}")
        if burst is not None:
            print(f"I/Q shape={burst.iq.shape}  PRF={burst.prf_hz:g} Hz")
        print("range(m)  rate(m/s)  Doppler(Hz)  az(deg)  el(deg)  SNR(dB)")
        for m in frame.measurements:
            print(f"{m.range_m:8.2f}  {m.radial_velocity_mps:9.2f}  {m.measured_doppler_hz:11.2f}  "
                  f"{degrees(m.azimuth_rad):7.2f}  {degrees(m.elevation_rad):7.2f}  "
                  f"{m.snr_db:7.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
