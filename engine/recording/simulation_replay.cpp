#include "recording/simulation_replay.h"

#include "core/scene_json.h"
#include "recording/sqlite_utils.h"

#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {
namespace {

using db::Statement;
using detail::Json;

void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

struct Archive {
    db::Database db;
    Scene scene;
    Tick sampling;
    Tick checkpointing;
    std::vector<Tick> ends;

    explicit Archive(const std::filesystem::path& path)
        : db(db::open(path, SQLITE_OPEN_READONLY)) {
        db::exec(db.get(), "BEGIN");
        Statement meta(db.get(), "SELECT schema_version,complete,total_ticks,dt,seed,sample_every_ticks "
                                 "FROM metadata");
        require(meta.next() && meta.integer(0) == 2, "replay requires recording schema 2");
        require(meta.integer(1) == 1, "incomplete recording");
        Statement config(db.get(), "SELECT json FROM scene_config");
        require(config.next(), "missing initial scene");
        scene = detail::parse_scene(Json::parse(config.text(0)), true);
        require(scene.dt == meta.number(3) && std::to_string(scene.seed) == meta.text(4),
                "initial scene disagrees with metadata");
        sampling = meta.integer(5);
        Statement interval(db.get(), "SELECT checkpoint_every_ticks FROM metadata");
        require(interval.next(), "missing checkpoint interval");
        checkpointing = interval.integer(0);
        require(sampling > 0 && checkpointing > 0, "invalid recording interval");

        Statement episodes(db.get(), "SELECT episode_id,tick FROM samples WHERE is_final=1 "
                                     "ORDER BY episode_id,tick");
        Tick total = 0;
        while (episodes.next()) {
            const Tick end = episodes.integer(1);
            require(episodes.integer(0) == static_cast<std::int64_t>(ends.size()) &&
                    end >= 0 && end <= std::numeric_limits<Tick>::max() - total,
                    "invalid episode boundaries");
            ends.push_back(end);
            total += end;
        }
        require(!ends.empty() && total == meta.integer(2), "recording duration mismatch");
    }

    void validate_row_ranges() const {
        Statement invalid(db.get(), R"sql(
            SELECT 1 FROM samples WHERE episode_id<0 OR episode_id>=?1
            UNION ALL SELECT 1 FROM checkpoints WHERE episode_id<0 OR episode_id>=?1
            UNION ALL SELECT 1 FROM events WHERE episode_id<0 OR episode_id>=?1 OR sequence<1
            UNION ALL SELECT 1 FROM entity_states WHERE episode_id<0 OR episode_id>=?1
            LIMIT 1
        )sql");
        invalid.parameters(static_cast<std::int64_t>(ends.size()));
        require(!invalid.next(), "invalid episode ID or event sequence");
    }
};

void apply_edit(World& world, const Statement& event) {
    const auto type = event.text(2);
    const auto payload = Json::parse(event.text(4));
    if (type == "CLEAR_ENTITIES") {
        world.clear_entities();
        return;
    }
    const auto text = event.text(3);
    EntityId id = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, id);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "invalid event entity ID");
    if (type == "CREATE_ENTITY") {
        auto entity = detail::read_entity(payload);
        require(entity.id == id, "creation ID mismatch");
        world.create_entity(std::move(entity));
    } else if (type == "REMOVE_ENTITY") {
        require(world.remove_entity(id), "removed unknown entity " + text);
    } else if (type == "SET_ATTITUDE") {
        world.set_entity_attitude(id, detail::read_vector(payload, "attitude"));
    } else {
        throw std::runtime_error("unknown event type " + type);
    }
}

// Stream edits in their original call order, including multiple changes at one tick.
class EventCursor {
public:
    EventCursor(sqlite3* db, std::int64_t episode, std::int64_t sequence)
        : rows_(db, "SELECT sequence,tick,event_type,entity_id,payload FROM events "
                    "WHERE episode_id=? AND sequence>? ORDER BY sequence"), sequence_(sequence) {
        rows_.parameters(episode, sequence);
        pending_ = rows_.next();
    }

    void advance_to(World& world, Tick target) {
        while (pending_ && rows_.integer(1) <= target) {
            const Tick tick = rows_.integer(1);
            require(tick >= world.tick() && rows_.integer(0) == sequence_ + 1, "event order mismatch");
            world.advance(tick - world.tick());
            apply_edit(world, rows_);
            ++sequence_;
            pending_ = rows_.next();
        }
        world.advance(target - world.tick());
    }

    std::int64_t sequence() const { return sequence_; }
    bool pending() const { return pending_; }

private:
    Statement rows_;
    std::int64_t sequence_;
    bool pending_;
};

void compare_states(Statement& rows, Tick tick, const std::vector<EntityStateRecord>& states) {
    std::int64_t ordinal = 0;
    for (const auto& entity : states) {
        const auto id = std::to_string(entity.id);
        require(rows.next() && rows.integer(0) == tick && rows.integer(1) == ordinal++
                && rows.text(2) == id, "entity order mismatch at ID " + id);
        int column = 3;
        for (const auto& vector : {entity.position, entity.velocity, entity.attitude}) {
            for (int axis = 0; axis < 3; ++axis) {
                const double difference = std::abs(vector[axis] - rows.number(column++));
                if (!std::isfinite(difference) || difference >= 1e-8) {
                    throw std::runtime_error("state mismatch for entity " + id);
                }
            }
        }
    }
}

}  // namespace

ReplayReport SimulationReplay::verify(const std::filesystem::path& path) {
    Archive archive(path);
    archive.validate_row_ranges();
    auto* db = archive.db.get();
    ReplayReport report;
    World world(archive.scene);
    Statement samples(db, "SELECT tick,entity_count,is_final FROM samples WHERE episode_id=? ORDER BY tick");
    Statement states(db, "SELECT tick,ordinal,entity_id,x,y,z,vx,vy,vz,roll,pitch,yaw "
                         "FROM entity_states WHERE episode_id=? ORDER BY tick,ordinal");
    Statement checkpoints(db, "SELECT tick,last_sequence,entities_json FROM checkpoints "
                              "WHERE episode_id=? ORDER BY tick");
    for (const auto end : archive.ends) {
        const auto episode = report.episodes;
        world.reset();
        EventCursor edits(db, episode, 0);
        samples.parameters(episode);
        states.parameters(episode);
        checkpoints.parameters(episode);
        Tick tick = 0;
        try {
            for (;;) {
                edits.advance_to(world, tick);
                const bool final = tick == end;
                const bool sampled = final || tick % archive.sampling == 0;
                const bool checkpoint = final || tick % archive.checkpointing == 0;
                if (sampled) {
                    require(samples.next() && samples.integer(0) == tick &&
                            samples.integer(1) == static_cast<std::int64_t>(world.entity_count()) &&
                            samples.integer(2) == static_cast<std::int64_t>(final),
                            "sample missing or inconsistent");
                    compare_states(states, tick, world.entities_.dynamic_states());
                    ++report.samples;
                }
                if (checkpoint) {
                    require(checkpoints.next() && checkpoints.integer(0) == tick &&
                            checkpoints.integer(1) == edits.sequence(), "checkpoint or event count mismatch");
                    require(Json::parse(checkpoints.text(2)) == detail::entities_json(world.entities_.snapshot()),
                            "checkpoint state mismatch");
                    ++report.checkpoints;
                }
                if (final) break;
                ++tick;
            }
            require(!edits.pending() && !samples.next() && !states.next() && !checkpoints.next(),
                    "extra data after last tick");
        } catch (const std::exception& error) {
            throw std::runtime_error("episode " + std::to_string(episode) + ", tick " +
                                     std::to_string(tick) + ": " + error.what());
        }
        report.events += edits.sequence();
        report.ticks += end;
        ++report.episodes;
    }
    return report;
}

std::unique_ptr<World> SimulationReplay::restore(
    const std::filesystem::path& path, std::int64_t episode, Tick target) {
    Archive archive(path);
    require(episode >= 0 && static_cast<std::size_t>(episode) < archive.ends.size() &&
            target >= 0 && target <= archive.ends[episode], "target outside recorded episode");
    Statement checkpoint(archive.db.get(), "SELECT tick,last_sequence,entities_json FROM checkpoints "
                                           "WHERE episode_id=? AND tick<=? ORDER BY tick DESC LIMIT 1");
    checkpoint.parameters(episode, target);
    require(checkpoint.next() && checkpoint.integer(0) >= 0 && checkpoint.integer(1) >= 0,
            "missing or invalid checkpoint");
    auto world = std::make_unique<World>(std::move(archive.scene));
    world->episode_id_ = static_cast<std::uint64_t>(episode);
    world->clock_ = SimulationClock(world->clock_.dt(), checkpoint.integer(0));
    world->clear_entities();
    const auto entities = Json::parse(checkpoint.text(2));
    require(entities.is_array(), "invalid checkpoint entities");
    for (const auto& entity : entities) world->create_entity(detail::read_entity(entity));
    EventCursor edits(archive.db.get(), episode, checkpoint.integer(1));
    edits.advance_to(*world, target);
    return world;
}

}  // namespace sim
