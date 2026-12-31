"""Write-only experiment sink. The estimator never opens this database."""

import json
import sqlite3
from pathlib import Path


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE decisions (
    id INTEGER PRIMARY KEY, episode_id INTEGER, start_tick INTEGER, tick INTEGER,
    action INTEGER, UNIQUE(episode_id, tick)
);
CREATE TABLE frames (
    id INTEGER PRIMARY KEY, decision_id INTEGER REFERENCES decisions,
    tick INTEGER, time_s REAL, platform_id TEXT, sensor_id TEXT, sampled INTEGER,
    origin_m TEXT, sensor_to_enu TEXT, UNIQUE(decision_id, tick, platform_id, sensor_id)
);
CREATE TABLE measurements (
    frame_id INTEGER REFERENCES frames, ordinal INTEGER, range_m REAL,
    azimuth_rad REAL, elevation_rad REAL, signal_class INTEGER, signal_sampled INTEGER NOT NULL,
    radial_velocity_mps REAL, measured_doppler_hz REAL, snr_db REAL,
    PRIMARY KEY(frame_id, ordinal)
);
CREATE TABLE iq_blocks (
    frame_id INTEGER, ordinal INTEGER, sample_rate_hz REAL NOT NULL,
    samples_c64le BLOB NOT NULL, log_ratios TEXT, mode_probs TEXT,
    PRIMARY KEY(frame_id, ordinal),
    FOREIGN KEY(frame_id, ordinal) REFERENCES measurements(frame_id, ordinal)
);
CREATE TABLE beliefs (
    decision_id INTEGER REFERENCES decisions, frame_id INTEGER REFERENCES frames,
    track_id TEXT, existence_prob REAL, mean TEXT, covariance TEXT, mode_probs TEXT,
    association_probs TEXT
);
CREATE TABLE entity_truth (
    frame_id INTEGER REFERENCES frames, entity_id TEXT, position TEXT, velocity TEXT,
    emitter_mode TEXT, PRIMARY KEY(frame_id, entity_id)
);
CREATE TABLE mode_changes (
    decision_id INTEGER REFERENCES decisions, tick INTEGER, entity_id TEXT, mode TEXT,
    PRIMARY KEY(decision_id, tick, entity_id)
);
CREATE TABLE return_truth (
    frame_id INTEGER, ordinal INTEGER, source_id TEXT,
    PRIMARY KEY(frame_id, ordinal),
    FOREIGN KEY(frame_id, ordinal) REFERENCES measurements(frame_id, ordinal)
);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class ExperimentLog:
    def __init__(self, path, mode_names, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)
        self._modes = tuple(mode_names)
        self._db = sqlite3.connect(self.path)
        try:
            self._db.executescript(SCHEMA)
            with self._db:
                self._db.executemany("INSERT INTO metadata VALUES (?,?)", [
                    (key, _json(value)) for key, value in {**metadata, "modes": self._modes}.items()
                ])
        except Exception:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._db.close()

    def _beliefs(self, decision, frame_id, tracks, association=None):
        for i, track in enumerate(tracks):
            probs = dict(zip(self._modes, track.mode_probabilities.tolist(), strict=True))
            self._db.execute("INSERT INTO beliefs VALUES (?,?,?,?,?,?,?,?)", (
                decision, frame_id, track.track_id, track.existence_prob,
                _json(track.mean.tolist()), _json(track.covariance.tolist()), _json(probs),
                None if association is None else _json(association[i].tolist()),
            ))

    def append(self, info, result, truth=None, mode_changes=()):
        """Commit one complete decision, including skipped and zero-return frames."""
        frames = info["observations"]
        if info["tick"] != result.tick or (truth is not None and len(truth) != len(frames)):
            raise ValueError("decision or truth interval mismatch")
        if mode_changes and truth is None:
            raise ValueError("mode changes require evaluation labels")
        identity = ("episode_id", "tick", "platform_id", "sensor_id")
        with self._db:
            decision = self._db.execute(
                "INSERT INTO decisions(episode_id,start_tick,tick,action) VALUES (?,?,?,?)",
                (info["episode_id"], info["start_tick"], info["tick"], info["action"]),
            ).lastrowid
            for change in mode_changes:
                if not (info["start_tick"] < change.tick <= result.tick or
                        change.tick == info["start_tick"] == 0):
                    raise ValueError("mode change outside decision interval")
                self._db.execute("INSERT INTO mode_changes VALUES (?,?,?,?)",
                                 (decision, change.tick, str(change.entity_id), change.mode))
            for i, (frame, posterior) in enumerate(zip(frames, result.frames, strict=True)):
                if frame.episode_id != info["episode_id"] or any(
                    getattr(frame, k) != getattr(posterior, k) for k in identity
                ):
                    raise ValueError("estimate belongs to another frame")
                key = self._db.execute("INSERT INTO frames VALUES (NULL,?,?,?,?,?,?,?,?)", (
                    decision, frame.tick, frame.time, str(frame.platform_id), str(frame.sensor_id),
                    frame.sampled, _json(frame.origin_m), _json(frame.sensor_to_enu),
                )).lastrowid
                returns = frame.measurements
                self._db.executemany("INSERT INTO measurements VALUES (?,?,?,?,?,?,?,?,?,?)", [
                    (key, j, m.range_m, m.azimuth_rad, m.elevation_rad, m.signal_class,
                     m.signal_sampled, m.radial_velocity_mps, m.measured_doppler_hz, m.snr_db)
                    for j, m in enumerate(returns)
                ])
                ratios = posterior.iq_log_ratios
                probs = posterior.iq_probabilities
                if ratios is not None and ratios.shape != (len(returns), len(self._modes)):
                    raise ValueError("I/Q evidence does not match measurements")
                for j, measurement in enumerate(returns):
                    iq = measurement.iq
                    if iq is None:
                        if ratios is not None:
                            raise ValueError("missing I/Q samples for recorded evidence")
                        continue
                    self._db.execute("INSERT INTO iq_blocks VALUES (?,?,?,?,?,?)", (
                        key, j, measurement.iq_sample_rate_hz, iq.astype("<c8", copy=False).tobytes(),
                        None if ratios is None else _json(ratios[j].tolist()),
                        None if probs is None else _json(dict(zip(self._modes, probs[j].tolist(), strict=True))),
                    ))
                self._beliefs(decision, key, posterior.tracks, posterior.association)
                if truth is None:
                    continue
                labels = truth[i]
                if any(getattr(frame, k) != getattr(labels, k) for k in identity):
                    raise ValueError("truth belongs to another frame")
                modes = labels.emitter_modes
                self._db.executemany("INSERT INTO entity_truth VALUES (?,?,?,?,?)", [
                    (key, str(e.id), _json(e.position), _json(e.velocity), modes.get(e.id))
                    for e in labels.entities
                ])
                if not labels.source_ids_available:
                    continue  # Spectral peaks have no guaranteed unique source.
                self._db.executemany("INSERT INTO return_truth VALUES (?,?,?)", [
                    (key, j, None if source is None else str(source))
                    for j, source in zip(range(len(returns)), labels.source_ids, strict=True)
                ])
            # A decision can end after the last scan, or contain no scan at all.
            self._beliefs(decision, None, result.tracks)
