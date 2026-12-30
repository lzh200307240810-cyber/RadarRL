import os
import sqlite3
import subprocess
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from env.simulation_env import SimulationEnv
from sim_engine import EventPriority, World


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scenes" / "multi_target.json"
RADAR = ROOT / "scenes" / "radar_geometry.json"
DEMO = os.environ.get("SIM_DEMO", ROOT / "build" / "sim_demo")


class WorldTests(unittest.TestCase):
    def test_cpp_trajectory(self):
        # Compare both targets at every tick against the standalone executable.
        with TemporaryDirectory() as directory:
            file = Path(directory) / "cpp.sqlite"
            subprocess.run(
                [DEMO, "--scene", SCENE, "--batch", "--record", file, "--sample-every", "1"],
                check=True,
                timeout=15,
            )
            with closing(sqlite3.connect(file)) as db:
                rows = db.execute(
                    "SELECT tick, entity_id, x, y, z, vx, vy, vz, roll, pitch, yaw "
                    "FROM entity_states ORDER BY tick, ordinal"
                ).fetchall()
        self.assertEqual(len(rows), 2002)
        world = World(SCENE)
        world.schedule_periodic(5, "sensor", EventPriority.SENSOR)
        for tick in range(1001):
            if tick:
                world.advance()
            state = world.snapshot()
            self.assertEqual((state.tick, state.time), (tick, tick * world.dt))
            self.assertEqual(len(state.entities), 2)
            for ordinal, entity in enumerate(state.entities):
                row = rows[2 * tick + ordinal]
                self.assertEqual((tick, str(entity.id)), row[:2])
                self.assertEqual(entity.position + entity.velocity + entity.attitude, row[2:])

    def test_events_and_snapshot_ownership(self):
        world = World(SCENE)
        world.advance(3)
        saved = world.snapshot()
        once = world.schedule_once(2, "sample", EventPriority.SENSOR)
        periodic = world.schedule_periodic(2, "link", EventPriority.CHANNEL)
        self.assertEqual(world.advance(0)["events"], [])
        events = world.advance(5)["events"]
        self.assertEqual([(e.tick, e.name) for e in events],
                         [(5, "link"), (5, "sample"), (7, "link")])
        self.assertEqual(events[0].time, 0.05)
        self.assertEqual(events[0].priority, EventPriority.CHANNEL)
        self.assertFalse(world.cancel_event(once))
        self.assertTrue(world.cancel_event(periodic))
        self.assertEqual(world.advance(7)["events"], [])
        world.schedule_once(1, "discard")
        world.reset(seed=99)
        self.assertEqual((world.seed, world.tick, world.pending_event_count), (99, 0, 0))
        self.assertEqual(saved.tick, 3)
        self.assertAlmostEqual(saved.entities[0].position[0], 0.3)
        with self.assertRaises(AttributeError):
            saved.entities[0].position = (1, 2, 3)
        with self.assertRaises(ValueError):
            world.schedule_once(0, "invalid")
        with self.assertRaises(ValueError):
            world.schedule_periodic(5, "")
        with self.assertRaises(ValueError):
            world.advance(-1)


class EnvironmentTests(unittest.TestCase):
    def test_action_and_boundary(self):
        env = SimulationEnv(RADAR, max_ticks=107)
        self.addCleanup(env.close)
        with self.assertRaises(RuntimeError):
            env.step(1)
        obs, config = env.reset(seed=12)
        self.assertEqual(config, {"seed": 12, "dt": 0.01})
        self.assertEqual(obs, {"tick": 0, "time": 0.0, "frames": ()})
        with self.assertRaises(ValueError):
            env.step(2)
        obs, reward, terminated, truncated, info = env.step(1)
        self.assertEqual((obs["tick"], obs["time"], len(obs["frames"])), (50, 0.5, 10))
        self.assertEqual((reward, terminated, truncated), (0.0, False, False))
        self.assertEqual((info["start_tick"], info["ticks"], info["action"]), (0, 50, 1))
        self.assertEqual(Counter(e.name for e in info["events"]),
                         {"channel": 25, "sensor": 10, "belief": 10, "decision": 1})
        self.assertEqual([e.name for e in info["events"] if e.tick == 50],
                         ["channel", "sensor", "belief", "decision"])
        idle = env.step(0)[4]["events"]
        self.assertFalse(any(e.name == "sensor" for e in idle))
        self.assertEqual(sum(e.name == "belief" for e in idle), 10)
        obs, _, terminated, truncated, info = env.step(1)
        self.assertEqual((obs["tick"], info["ticks"], terminated, truncated), (107, 7, False, True))
        self.assertEqual([e.tick for e in info["events"] if e.name == "sensor"], [105])
        with self.assertRaises(RuntimeError):
            env.step(0)
        env.reset(seed=12)
        self.assertEqual(env.snapshot().tick, 0)
        self.assertEqual(len(env.step(1)[4]["events"]), 46)

    def test_parallel_environments(self):
        first = SimulationEnv(RADAR)
        second = SimulationEnv(RADAR, decision_ticks=17)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        barrier = Barrier(2, timeout=5)

        def run(env, action, seed):
            _, config = env.reset(seed=seed)
            barrier.wait()
            samples = 0
            for _ in range(20):
                obs, _, _, _, info = env.step(action)
                self.assertTrue(all(frame.sampled == bool(action) for frame in obs["frames"]))
                events = info["events"]
                samples += sum(e.name == "sensor" for e in events)
            return env.snapshot().tick, samples, config["seed"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(run, first, 1, 10)
            b = pool.submit(run, second, 0, 20)
            self.assertEqual(a.result(), (1000, 200, 10))
            self.assertEqual(b.result(), (340, 0, 20))
        first.reset()
        self.assertEqual(second.snapshot().tick, 340)
        self.assertAlmostEqual(second.snapshot().entities[1].position[0], 134.0)


if __name__ == "__main__":
    unittest.main()
