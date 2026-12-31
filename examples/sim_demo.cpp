#include "core/scene_loader.h"
#include "core/simulation_runner.h"
#include "recording/simulation_replay.h"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <conio.h>
#include <io.h>
#else
#include <poll.h>
#endif

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

void print_snapshot(const sim::WorldSnapshot& snapshot) {
    std::cout << "tick=" << snapshot.tick << " time=" << snapshot.time << " s\n";
    for (const auto& entity : snapshot.entities) {
        std::cout << entity.id << ' ' << entity.name
                  << " position (m): " << entity.position.transpose()
                  << " velocity (m/s): " << entity.velocity.transpose()
                  << " RPY (rad): " << entity.attitude().transpose()
                  << " type=" << entity.platform_type
                  << " sensors=" << entity.sensor_count();
        if (entity.transmitter_count() || entity.receiver_count()) {
            std::cout << " transmitters=" << entity.transmitter_count()
                      << " receivers=" << entity.receiver_count();
        }
        std::cout << '\n';
    }
    std::cout << std::flush;
}

void print_scans(const std::vector<sim::SensorScan>& scans) {
    for (const auto& scan : scans) {
        std::cout << "radar tick=" << scan.tick << " time=" << scan.time
                  << " s platform=" << scan.platform_id << " sensor=" << scan.sensor_id
                  << " returns=" << scan.measurements.size() << '\n';
        for (const auto& m : scan.measurements) {
            std::cout << "  range_m=" << m.range_m << " azimuth_rad=" << m.azimuth_rad
                      << " elevation_rad=" << m.elevation_rad << '\n';
        }
    }
}

void print_receivers(const std::vector<sim::ReceiverFrame>& frames) {
    for (const auto& frame : frames) {
        std::cout << "receiver tick=" << frame.tick << " time=" << frame.time
                  << " s platform=" << frame.platform_id << " receiver=" << frame.receiver_id
                  << " iq_samples=" << frame.iq.size() << '\n';
    }
}

// Windows console keys are immediate. Redirected commands work one byte at a time.
int read_key() {
#ifdef _WIN32
    if (_isatty(_fileno(stdin))) {
        if (_kbhit()) return _getch();
        std::this_thread::sleep_for(20ms);
        return 0;
    }
#else
    pollfd input{0, POLLIN, 0};
    if (poll(&input, 1, 20) == 0) return 0;
#endif
    return std::getchar();
}

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--verify") {
        const auto report = sim::SimulationReplay::verify(argv[2]);
        std::cout << "Verified episodes=" << report.episodes << " ticks=" << report.ticks
                  << " events=" << report.events << " samples=" << report.samples
                  << " checkpoints=" << report.checkpoints << '\n';
        return 0;
    }
    bool batch = false;
    const char* path = nullptr;
    std::optional<bool> record;
    const char* output = nullptr;
    std::int64_t interval = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const bool has_value = i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--");
        if (arg == "--batch" && !batch) {
            batch = true;
        } else if (arg == "--scene" && !path && has_value) {
            path = argv[++i];
        } else if (arg == "--record" && !record.has_value()) {
            record = true;
            if (has_value) output = argv[++i];
        } else if (arg == "--no-record" && !record.has_value()) {
            record = false;
        } else if (arg == "--sample-every" && !interval && has_value) {
            const std::string_view number = argv[++i];
            const auto end = number.data() + number.size();
            const auto parsed = std::from_chars(number.data(), end, interval);
            if (parsed.ec != std::errc{} || parsed.ptr != end || interval <= 0) {
                throw std::invalid_argument("--sample-every expects a positive integer");
            }
        } else {
            throw std::invalid_argument("Usage: sim_demo [--scene file.json] [--batch] "
                                        "[--record [file.sqlite] | --no-record] [--sample-every N]\n"
                                        "       sim_demo --verify file.sqlite");
        }
    }

    auto scene = sim::SceneLoader::load(path ? path : SIM_DEFAULT_SCENE);
    if (record.has_value()) scene.recording.enabled = *record;
    if (output) scene.recording.output = output;
    if (interval) scene.recording.sample_every_ticks = interval;
    if (interval && !scene.recording.enabled) {
        throw std::invalid_argument("--sample-every requires recording to be enabled");
    }
    auto show_recording = [](const std::filesystem::path& file) {
        if (!file.empty()) std::cout << "Recording: " << file.string() << '\n';
    };
    std::cout << "Scene: " << scene.name << " | seed=" << scene.seed
              << " | entities=" << scene.entities.size() << '\n';
    if (batch) {
        sim::World world(std::move(scene));
        show_recording(world.recording_path());
        world.advance(1000);
        world.finish_recording();
        print_snapshot(world.snapshot());
        print_scans(world.latest_sensor_scans());
        print_receivers(world.latest_receiver_frames());
        return 0;
    }
    std::cout << "Real-time simulation | dt = " << scene.dt << " s\n"
              << "[P] Pause/resume  [S] Pause and step  [R] Reset and pause  [Q] Quit\n"
              << "[1] 0.5x  [2] 1x  [3] 2x\n" << std::fixed << std::setprecision(2);
    sim::SimulationRunner runner(std::move(scene));
    show_recording(runner.recording_path());
    runner.start();
    auto report = [&] {
        const bool paused = runner.state() == sim::SimulationRunner::State::Paused;
        std::cout << (paused ? "[Paused] " : "[Running] ") << runner.time_scale() << "x ";
        const auto scans = runner.latest_sensor_scans();
        print_snapshot(runner.snapshot());
        print_scans(scans);
        print_receivers(runner.latest_receiver_frames());
    };
    report();
    auto next_report = Clock::now() + 1s;
    for (;;) {
        switch (read_key()) {
        case 'q': case 'Q': case EOF:
            runner.stop();
            return 0;
        case 'p': case 'P':
            if (runner.state() == sim::SimulationRunner::State::Paused) runner.resume();
            else runner.pause();
            break;
        case 's': case 'S':
            runner.pause();
            runner.step();
            break;
        case 'r': case 'R': runner.reset(); break;
        case '1': runner.set_time_scale(0.5); break;
        case '2': runner.set_time_scale(1.0); break;
        case '3': runner.set_time_scale(2.0); break;
        default:
            if (Clock::now() < next_report ||
                runner.state() == sim::SimulationRunner::State::Paused) continue;
            report();
            next_report += 1s;
            if (next_report <= Clock::now()) next_report = Clock::now() + 1s;
            continue;
        }
        report();
        next_report = Clock::now() + 1s;
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
