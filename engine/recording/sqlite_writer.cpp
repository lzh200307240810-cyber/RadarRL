#include "recording/simulation_recorder.h"

#include "core/scene_json.h"
#include "recording/sqlite_utils.h"

#include <cstdio>
#include <type_traits>

namespace sim {
namespace {

using detail::Json;
using db::Database;
using db::Statement;
using db::exec;

std::string scene_json(const Scene& scene) {
    return Json{{"name", scene.name}, {"description", scene.description}, {"dt", scene.dt},
                {"seed", scene.seed}, {"entities", detail::entities_json(scene.entities)}}.dump();
}

Database open_new(const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    // SQLITE_OPEN_EXCLUSIVE cannot reserve a new database. Reserve the name atomically.
#ifdef _WIN32
    std::FILE* file = nullptr;
    _wfopen_s(&file, path.c_str(), L"wbx");
#else
    auto* file = std::fopen(path.c_str(), "wbx");
#endif
    if (!file) throw std::runtime_error("Cannot create new recording (exists or inaccessible): " +
                                       path.string());
    std::fclose(file);
    return db::open(path, SQLITE_OPEN_READWRITE);
}

void initialize(sqlite3* db, const Scene& scene) {
    exec(db, R"sql(
        PRAGMA foreign_keys = ON;
        BEGIN;
        CREATE TABLE metadata(
            schema_version INTEGER, engine_version TEXT, start_utc TEXT,
            scene_name TEXT, dt REAL, seed TEXT, coordinate_system TEXT,
            sample_every_ticks INTEGER, total_ticks INTEGER, complete INTEGER,
            checkpoint_every_ticks INTEGER
        );
        CREATE TABLE scene_config(json TEXT NOT NULL);
        CREATE TABLE events(
            episode_id INTEGER, sequence INTEGER, tick INTEGER NOT NULL,
            event_type TEXT NOT NULL, entity_id TEXT, payload TEXT NOT NULL,
            PRIMARY KEY(episode_id, sequence)
        ) WITHOUT ROWID;
        CREATE TABLE checkpoints(
            episode_id INTEGER, tick INTEGER, last_sequence INTEGER NOT NULL,
            entities_json TEXT NOT NULL,
            PRIMARY KEY(episode_id, tick)
        ) WITHOUT ROWID;
        CREATE TABLE samples(
            episode_id INTEGER, tick INTEGER, entity_count INTEGER, is_final INTEGER,
            PRIMARY KEY(episode_id, tick)
        ) WITHOUT ROWID;
        CREATE UNIQUE INDEX episode_end ON samples(episode_id) WHERE is_final=1;
        CREATE TABLE entity_states(
            episode_id INTEGER, tick INTEGER, entity_id TEXT, ordinal INTEGER,
            x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL,
            vx REAL NOT NULL, vy REAL NOT NULL, vz REAL NOT NULL,
            roll REAL NOT NULL, pitch REAL NOT NULL, yaw REAL NOT NULL,
            PRIMARY KEY(episode_id, tick, ordinal),
            FOREIGN KEY(episode_id, tick) REFERENCES samples ON DELETE CASCADE
        ) WITHOUT ROWID;
        CREATE UNIQUE INDEX entity_history ON entity_states(episode_id, entity_id, tick);
    )sql");
    Statement(db, "INSERT INTO metadata VALUES(2,'M4.5',CURRENT_TIMESTAMP,?,?,?,'ENU',?,0,0,?)")
        .insert(scene.name, scene.dt, std::to_string(scene.seed), scene.recording.sample_every_ticks,
                scene.recording.checkpoint_every_ticks);
    Statement(db, "INSERT INTO scene_config VALUES(?)").insert(scene_json(scene));
    exec(db, "COMMIT");
}

void write_event(Statement& row, const RecordingEvent& event) {
    std::visit([&](const auto& edit) {
        using T = std::decay_t<decltype(edit)>;
        std::string type, id;
        Json payload = Json::object();
        if constexpr (std::is_same_v<T, ClearEntities>) {
            type = "CLEAR_ENTITIES";
        } else {
            id = std::to_string(edit.id);
            if constexpr (std::is_same_v<T, Entity>) {
                type = "CREATE_ENTITY";
                payload = detail::entity_json(edit);
            } else if constexpr (std::is_same_v<T, SetAttitude>) {
                type = "SET_ATTITUDE";
                payload = detail::vector_json(edit.radians);
            } else {
                type = "REMOVE_ENTITY";
            }
        }
        row.insert(event.episode_id, event.sequence, event.tick, type, id, payload.dump());
    }, event.edit);
}

}  // namespace

void SimulationRecorder::write_loop(const Scene& scene) {
    auto db = open_new(path_);
    initialize(db.get(), scene);
    Statement event_row(db.get(), "INSERT INTO events VALUES(?,?,?,?,NULLIF(?,''),?)");
    Statement checkpoint_row(db.get(), "INSERT INTO checkpoints VALUES(?,?,?,?)");
    Statement sample_row(db.get(), "INSERT INTO samples VALUES(?,?,?,?)");
    Statement state_row(db.get(), "INSERT INTO entity_states VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)");
    {
        std::lock_guard lock(mutex_);
        ready_ = true;
        changed_.notify_all();
    }

    std::deque<RecordingEntry> batch;
    while (take_batch(batch)) {
        // On failure the statements are finalized and closing the connection rolls back.
        exec(db.get(), "BEGIN IMMEDIATE");
        for (const auto& entry : batch) {
            if (const auto* event = std::get_if<RecordingEvent>(&entry)) {
                write_event(event_row, *event);
                continue;
            }
            const auto& frame = std::get<RecordingFrame>(entry);
            if (frame.checkpoint) {
                checkpoint_row.insert(frame.episode_id, frame.tick, frame.last_sequence,
                                      detail::entities_json(*frame.checkpoint).dump());
            }
            if (!frame.states) continue;
            sample_row.insert(frame.episode_id, frame.tick, static_cast<std::int64_t>(frame.states->size()),
                              static_cast<std::int64_t>(frame.ends_episode));
            std::int64_t ordinal = 0;
            for (const auto& state : *frame.states) {
                const auto& p = state.position;
                const auto& v = state.velocity;
                const auto& a = state.attitude;
                state_row.insert(frame.episode_id, frame.tick, std::to_string(state.id), ordinal++,
                                 p.x(), p.y(), p.z(), v.x(), v.y(), v.z(), a.x(), a.y(), a.z());
            }
        }
        exec(db.get(), "COMMIT");
    }
    exec(db.get(), R"sql(
        UPDATE metadata SET
            complete = COALESCE((SELECT is_final FROM samples
                                  ORDER BY episode_id DESC, tick DESC LIMIT 1), 0),
            total_ticks = (SELECT COALESCE(SUM(tick),0) FROM samples WHERE is_final=1)
    )sql");
}

}  // namespace sim
