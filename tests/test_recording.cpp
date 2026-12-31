#include "core/scene_loader.h"
#include "core/simulation_runner.h"
#include "recording/simulation_replay.h"

#if defined(_WIN32) && defined(_MSC_VER)
#include <winsqlite/winsqlite3.h>
#else
#include <sqlite3.h>
#endif

#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

using namespace std::chrono_literals;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

class Reader {
public:
    explicit Reader(const std::filesystem::path& path, int mode = SQLITE_OPEN_READONLY) {
        sqlite3* raw = nullptr;
        const auto filename = path.u8string();
        const int rc = sqlite3_open_v2(reinterpret_cast<const char*>(filename.c_str()), &raw, mode, nullptr);
        db_.reset(raw);
        check(rc == SQLITE_OK, "failed to reopen recording");
        // Wait for any outstanding transaction before taking the test lock.
        check(sqlite3_busy_timeout(raw, 2000) == SQLITE_OK, "busy timeout failed");
    }

    std::string value(const char* sql) {
        sqlite3_stmt* raw = nullptr;
        check(sqlite3_prepare_v2(db_.get(), sql, -1, &raw, nullptr) == SQLITE_OK, "bad query");
        std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt(raw, sqlite3_finalize);
        check(sqlite3_step(raw) == SQLITE_ROW, "missing row");
        const auto* text = sqlite3_column_text(raw, 0);
        check(text != nullptr, "unexpected NULL");
        return reinterpret_cast<const char*>(text);
    }

    void exec(const char* sql) {
        if (sqlite3_exec(db_.get(), sql, nullptr, nullptr, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string(sql) + ": " + sqlite3_errmsg(db_.get()));
        }
    }

private:
    std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)> db_{nullptr, sqlite3_close_v2};
};

sim::Scene scene() {
    std::istringstream input(R"({
        "dt":0.01, "name":"test", "seed":18446744073709551615,
        "recording":{"enabled":true,"queue_capacity":1,"sample_every_ticks":5},
        "entities":[{"id":18446744073709551615,"name":"test","position":[0,0,1],
                     "velocity":[1,0,0],"attitude":[0.1,0.2,0.3],"sensors":[{"type":"camera"}]}]
    })");
    return sim::SceneLoader::load(input);
}

void samples(std::filesystem::path& file) {
    auto config = scene();
    config.recording.enabled = false;
    check(sim::World(config).recording_path().empty(), "unexpected default recording");
    sim::World world(scene());
    file = world.recording_path();
    world.advance(103);
    world.finish_recording();
    world.finish_recording();
    check(world.recording_path() == file, "recording path lost on close");
    Reader db(file);
    check(db.value("PRAGMA integrity_check") == "ok", "database corrupt");
    check(db.value("SELECT count(*) FROM samples") == "22", "queue lost frames");
    check(db.value("SELECT count(*) FROM entity_states WHERE tick % 5 = 0") == "21", "cadence");
    check(db.value("SELECT count(*) FROM entity_states WHERE tick=103 AND abs(x-1.03)<1e-9 "
                   "AND vx=1 AND yaw=0.3 AND entity_id='18446744073709551615'") == "1", "final state");
    check(db.value("SELECT count(*) FROM metadata WHERE complete=1 AND total_ticks=103 "
                   "AND seed='18446744073709551615' AND sample_every_ticks=5") == "1", "metadata");
    std::istringstream saved(db.value("SELECT json FROM scene_config"));
    const auto restored = sim::SceneLoader::load(saved);
    check(!restored.recording.enabled && restored.entities.at(0).sensor(0).type == "camera",
          "initial scene not reusable");
}

void episodes(std::filesystem::path& file) {
    sim::World world(scene());
    file = world.recording_path();
    world.advance(5);
    world.clear_entities();
    world.reset();
    world.create_entity({12, "extra"});
    world.advance(7);
    world.set_entity_attitude(12, {0, 0, 1.2});
    world.reset();
    world.finish_recording();
    Reader db(file);
    check(db.value("SELECT count(*) FROM samples WHERE tick=0") == "3", "episode IDs");
    check(db.value("SELECT count(*) FROM samples WHERE is_final=1") == "3", "episode ends");
    check(db.value("SELECT total_ticks FROM metadata") == "12", "tick count across resets");
    check(db.value("SELECT entity_count FROM samples WHERE episode_id=0 AND tick=5") == "0",
          "empty frame missing");
    check(db.value("SELECT count(*) FROM entity_states WHERE episode_id=0 AND tick=5") == "0",
          "removed entity remained on final tick");
    check(db.value("SELECT count(*) FROM entity_states WHERE episode_id=1 AND tick=7 "
                   "AND ordinal=1 AND entity_id='12' AND yaw=1.2") == "1", "runtime update lost");
}

void shutdown(std::filesystem::path& file) {
    sim::SimulationRunner runner(scene());
    file = runner.recording_path();
    runner.start();
    std::this_thread::sleep_for(100ms);
    runner.pause();
    runner.step();
    const auto last = runner.snapshot();
    runner.stop();
    check(last.tick > 1, "real-time runner stalled");
    check(sim::SimulationReplay::verify(file).ticks == last.tick, "real-time verification");
    auto config = scene();
    config.recording.output = file;
    bool refused = false;
    try {
        sim::World collision(config);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused, "overwrote an existing file");
    Reader db(file);
    check(db.value("SELECT total_ticks FROM metadata WHERE complete=1") == std::to_string(last.tick),
          "stop returned before final commit");
}

void expect_failure(auto operation, std::string_view reason) {
    try {
        operation();
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(reason) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected failure: " + std::string(reason));
}

void replay(std::filesystem::path& file) {
    auto config = scene();
    config.recording.sample_every_ticks = 3;
    config.recording.checkpoint_every_ticks = 4;
    const auto original = config.entities.front().id;
    sim::World world(config);
    file = world.recording_path();
    world.set_entity_attitude(original, {0, 0, 1.5});  // Tick 0.
    world.advance(2);
    world.create_entity({12, "old"});
    world.advance(2);
    // All four edits at tick 4 must already be reflected in this checkpoint.
    world.remove_entity(original);
    world.remove_entity(12);
    sim::Entity replacement{12, "replacement", {1, 2, 3}, {10, 0, 0}};
    replacement.mount_sensor({9, "camera"});
    world.create_entity(replacement);
    world.set_entity_attitude(12, {0.1, 0.2, 0.3});
    check(!world.remove_entity(99), "removed nonexistent entity");
    expect_failure([&] { world.create_entity(replacement); }, "duplicate entity ID");
    world.advance();
    world.create_entity({2, "extra"});
    world.advance();
    world.set_entity_attitude(12, {0.4, 0.5, 0.6});
    world.advance();
    const auto at_seven = world.snapshot();
    world.advance();
    world.clear_entities();
    world.advance();
    world.create_entity({44, "last"});
    world.advance();
    world.reset();
    world.advance(2);
    world.finish_recording();

    const auto report = sim::SimulationReplay::verify(file);
    check(report.episodes == 2 && report.ticks == 12 && report.events == 10, "replay totals");
    check(report.samples == 7 && report.checkpoints == 6, "independent recording intervals");
    auto restored = sim::SimulationReplay::restore(file, 0, 7);
    check(restored->tick() == 7 && restored->time() == at_seven.time, "wrong restored time");
    check(restored->recording_path().empty(), "restoration created a recording");
    check(restored->entity_count() == 2 && restored->snapshot().entities[0].id == 12,
          "restored entity order");
    check(restored->entity(12).sensor(9).type == "camera", "checkpoint lost sensor");
    check(restored->entity(12).position == at_seven.entities[0].position &&
          restored->entity(12).attitude() == at_seven.entities[0].attitude(), "post-checkpoint edits");
    restored->advance();
    check(restored->entity(12).position.x() > at_seven.entities[0].position.x(), "cannot continue");
    restored->reset();
    check(restored->has_entity(original) && !restored->has_entity(12), "reset lost initial scene");
    check(sim::SimulationReplay::restore(file, 0, 0)->entity(original).attitude().z() == 1.5,
          "tick-zero edit");
    check(sim::SimulationReplay::restore(file, 0, 8)->entity_count() == 0, "empty checkpoint");
    check(sim::SimulationReplay::restore(file, 0, 9)->has_entity(44), "creation at target tick");
    check(sim::SimulationReplay::restore(file, 1, 1)->has_entity(original), "cross-episode leak");
    expect_failure([&] { (void)sim::SimulationReplay::restore(file, 1, 3); }, "outside");
}

void scheduled(std::filesystem::path& file) {
    auto config = scene();
    config.recording.checkpoint_every_ticks = 5;
    sim::World world(config);
    file = world.recording_path();
    world.schedule_once(5, [](sim::World& w, sim::EventId) {
        w.create_entity({2, "extra", {0, 0, 0}, {10, 0, 0}});
    }, sim::EventPriority::Channel);
    world.schedule_periodic(5, [](sim::World& w, sim::EventId) {
        w.set_entity_attitude(2, {0, 0, w.time()});
    }, sim::EventPriority::Sensor);
    expect_failure([&] { world.reset(42); }, "same seed");
    check(world.seed() == config.seed && world.pending_event_count() == 2,
          "rejected seed change modified the current episode");
    world.advance(11);
    world.finish_recording();
    check(sim::SimulationReplay::verify(file).events == 3, "callback edits not replayed");
    auto branch = sim::SimulationReplay::restore(file, 0, 6);
    check(branch->pending_event_count() == 0 && branch->entity(2).position.x() == 0.1 &&
          branch->entity(2).attitude().z() == 0.05, "incorrect event checkpoint");
    branch->schedule_once(2, [](sim::World& w, sim::EventId) { w.remove_entity(2); });
    branch->advance(2);
    check(!branch->has_entity(2), "wrong deadline on restored world");
}

void radar(std::filesystem::path& file, bool iq) {
    auto config = scene();
    config.recording.checkpoint_every_ticks = 7;
    sim::Entity host{22, "station"};
    sim::SensorMount mount{1, "radar", true};
    mount.radar = {0.8, 0.2, 0.05, 0.03, 2.0, 880};
    if (iq) {
        mount.radar.iq_receiver = sim::IqConfig{0.24, 0.36, 300e6, 1.0, 2.0};
    } else {
        mount.radar.mode_receiver = {{"standby", {0.2, 0.8}}, {"vs", {0.9, 0.1}}};
        mount.radar.no_signal_class = 0;
    }
    config.entities[0].emitter_modes = {{0, "standby"}, {7, "vs"}};
    host.mount_sensor(mount);
    config.entities.push_back(host);
    sim::World world(config);
    file = world.recording_path();
    world.advance(10);
    const auto expected = world.latest_sensor_scans().at(0);
    world.finish_recording();
    check(sim::SimulationReplay::verify(file).events == 0, "scan became an entity edit");

    auto branch = sim::SimulationReplay::restore(file, 0, 8);
    check(branch->pending_event_count() == 1 && branch->latest_sensor_scans().empty(),
          "stale scan or duplicate task after checkpoint");
    branch->advance(2);
    const auto actual = branch->latest_sensor_scans().at(0);
    check(branch->entity(22).sensor(1).radar == mount.radar, "lost radar configuration");
    check(branch->entity(config.entities[0].id).emitter_mode_at(8) == "vs",
          "lost emitter timeline after checkpoint");
    check(actual.tick == 10 && actual == expected, "restored radar changed scan or timing");
    for (int i = 0; i < 20; ++i) {
        world.advance(5);
        branch->advance(5);
        check(world.latest_sensor_scans() == branch->latest_sensor_scans(),
              "random sequence diverged after checkpoint");
    }
}

void pulse_doppler(std::filesystem::path& file) {
    auto config = scene();
    config.entities[0].position = {130, 40, -5};
    config.entities[0].rcs_m2 = 3.5;
    sim::Entity station{1, "station"};
    sim::SensorMount mount{1, "radar", true};
    auto& pd = mount.radar.pulse_doppler.emplace();
    pd.retain_iq = true;
    pd.prf_hz = 4000;
    station.mount_sensor(mount);
    config.entities.push_back(station);
    sim::World world(config);
    file = world.recording_path();
    world.advance(10);
    const auto expected = world.latest_sensor_scans().at(0);
    world.finish_recording();
    auto restored = sim::SimulationReplay::restore(file, 0, 7);
    restored->advance(3);
    check(restored->entity(config.entities[0].id).rcs_m2 == 3.5, "lost RCS");
    check(expected.radar_burst && !expected.measurements.empty() &&
          restored->latest_sensor_scans().at(0) == expected, "inconsistent replayed pulse burst");
}

void array_station(std::filesystem::path& file) {
    auto config = sim::SceneLoader::load(ARRAY_STATION_SCENE);
    config.recording.enabled = true;
    config.recording.checkpoint_every_ticks = 7;
    auto second = config.entities[0].sensor(1);
    second.id = 2;
    second.radar.pulse_doppler->array = sim::PlanarArray{3, 5, .8, 1.5, 22.};
    config.entities[0].mount_sensor(second);
    sim::ObservationOptions options;
    options.beams = {{{1, 1}, {.23, .08}}, {{1, 2}, {-.31, .15}}};
    sim::World world(config);
    file = world.recording_path();
    const auto scans = world.advance_with_observations(10, options);
    check(scans.frames.size() == 4, "expected two scans on each panel");
    for (const auto& frame : scans.frames) {
        check(frame.beam && frame.beam->pointing == options.beams.at({1, frame.sensor_id}),
              "wrong steering command on panel");
    }
    const auto original = world.latest_receiver_frames();
    world.finish_recording();
    auto restored = sim::SimulationReplay::restore(file, 0, 7);
    (void)restored->advance_with_observations(3, options);
    check(restored->latest_sensor_scans() == world.latest_sensor_scans(), "panel replay diverged");
    const auto replayed = restored->latest_receiver_frames();
    check(original.size() == 8 && replayed.size() == 8, "lost sector receivers");
    for (std::size_t i = 0; i < original.size(); ++i) {
        check(original[i].boresight_enu && original[i].boresight_enu == replayed[i].boresight_enu &&
              original[i].iq == replayed[i].iq, "sector pattern or IQ lost during replay");
    }
}

void devices(std::filesystem::path& file) {
    auto config = scene();
    config.recording.checkpoint_every_ticks = 7;
    sim::ReceiverMount rx;
    rx.channel_id = 5;
    rx.update_period_s = 0.02;
    rx.offset_m = {0, 0, 1};
    rx.receiver = {1e-6, sim::Antenna{3.0}};
    config.entities[0].mount_receiver(rx);
    sim::World world(config);
    file = world.recording_path();
    world.advance(2);
    sim::Entity source{2, "source", {100, 0, 0}, {10, 0, 0}};
    sim::TransmitterMount tx;
    tx.channel_id = 5;
    tx.update_period_s = 0.1;
    tx.transmitter = {2, 300e6, sim::Antenna{2.5}};
    tx.attitude = {0.1, 0.2, 0.3};
    tx.emitter_modes = {{0, "vs"}, {5, "standby"}, {13, "rws"}};
    source.mount_transmitter(tx);
    world.create_entity(source);
    world.advance(5);
    // At checkpoint 7 the mode requested at tick 5 has not latched yet.
    const auto expected = world.advance_with_observations(19).receiver_frames;
    world.finish_recording();
    check(sim::SimulationReplay::verify(file).events == 1, "device edit not replayed");
    auto restored = sim::SimulationReplay::restore(file, 0, 7);
    check(restored->latest_receiver_frames().empty(), "stale receiver history");
    check(restored->entity(2).transmitter(0).attitude == tx.attitude, "transmitter pose lost");
    const auto actual = restored->advance_with_observations(19).receiver_frames;
    check(actual.size() == 10 && actual.size() == expected.size(), "receiver cadence changed");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i].tick == expected[i].tick && actual[i].iq == expected[i].iq,
              "receiver signal diverged after checkpoint");
    }
}

void divergence(std::filesystem::path& file) {
    sim::World world(scene());
    file = world.recording_path();
    world.advance(4);
    world.set_entity_attitude(scene().entities[0].id, {0, 0, 2});
    world.advance(7);
    world.finish_recording();
    const auto verify = [&] { (void)sim::SimulationReplay::verify(file); };
    verify();
    Reader editor(file, SQLITE_OPEN_READWRITE);
    editor.exec("UPDATE entity_states SET x=x+1 WHERE tick=5");
    expect_failure(verify, "episode 0, tick 5: state mismatch");
    editor.exec("UPDATE entity_states SET x=0.05 WHERE tick=5");
    editor.exec("UPDATE events SET payload='[0,0,1]' WHERE sequence=1");
    expect_failure(verify, "episode 0, tick 5: state mismatch");
    editor.exec("UPDATE events SET payload='[0,0,2]' WHERE sequence=1");
    editor.exec("DELETE FROM checkpoints WHERE tick=11");
    expect_failure(verify, "episode 0, tick 11: checkpoint");
    editor.exec("UPDATE metadata SET complete=0");
    expect_failure(verify, "incomplete");
    editor.exec("UPDATE metadata SET schema_version=1");
    expect_failure(verify, "schema 2");
}

void failure(std::filesystem::path& file) {
    sim::World world(scene());
    file = world.recording_path();
    Reader lock(file, SQLITE_OPEN_READWRITE);
    lock.exec("BEGIN IMMEDIATE");
    bool failed = false;
    try {
        world.advance(25);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    lock.exec("ROLLBACK");
    check(failed, "blocked writer did not wake the producer with an error");
    try {
        world.finish_recording();
        throw std::logic_error("finalization hid a writer failure");
    } catch (const std::runtime_error&) {}
    check(lock.value("SELECT complete FROM metadata") == "0", "incomplete data marked complete");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    std::filesystem::path file;
    if (name == "samples") samples(file);
    else if (name == "episodes") episodes(file);
    else if (name == "shutdown") shutdown(file);
    else if (name == "failure") failure(file);
    else if (name == "replay") replay(file);
    else if (name == "scheduled") scheduled(file);
    else if (name == "radar" || name == "iq") radar(file, name == "iq");
    else if (name == "devices") devices(file);
    else if (name == "pulse_doppler") pulse_doppler(file);
    else if (name == "array_station") array_station(file);
    else if (name == "divergence") divergence(file);
    else throw std::invalid_argument("unknown test name");
    std::filesystem::remove(file);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
