#include "core/scene_loader.h"
#include "core/world.h"
#include "signals/iq_block.h"

#include <pybind11/pybind11.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace py = pybind11;
using namespace sim;

namespace {

struct FiredEvent {
    EventId id;
    Tick tick;
    double time;
    std::string name;
    EventPriority priority;
};

py::tuple copy_tuple(const auto& values) {
    py::tuple result(values.size());
    std::size_t i = 0;
    for (const auto& value : values) {
        result[i++] = py::cast(value, py::return_value_policy::copy);
    }
    return result;
}

// Only use for an immutable Python-owned parent, never a live World buffer.
template<class Parent, auto Member>
py::tuple child_views(py::object self) {
    const auto& values = self.cast<const Parent&>().*Member;
    py::tuple result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = py::cast(&values[i], py::return_value_policy::reference_internal, self);
    }
    return result;
}

DeviceSelection selection(const std::vector<DeviceKey>& keys) {
    DeviceSelection selected(keys.begin(), keys.end());
    if (selected.size() != keys.size()) {
        throw std::invalid_argument("duplicate device in schedule");
    }
    return selected;
}

template<class T>
py::tuple move_tuple(std::vector<T>& values) {
    py::tuple result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = py::cast(std::move(values[i]));
    }
    return result;
}

// The array keeps its immutable frame or measurement alive even after reset.
template<class T>
py::object iq_view(py::object self) {
    const auto& iq = self.cast<const T&>().iq;
    if (iq.empty()) return py::none();
    py::array_t<std::complex<float>> block(iq.size(), iq.data(), self);
    block.attr("setflags")(false);
    return block;
}

// Only native data crosses the simulation loop. No Python calls while the GIL
// is released, and no references to live entities escape the instance lock.
class PythonWorld {
public:
    PythonWorld(const std::filesystem::path& path, std::optional<std::uint64_t> seed,
                bool capture_truth)
        : capture_truth_(capture_truth), world_(load(path, seed)) {}

    void reset(std::optional<std::uint64_t> seed) {
        std::lock_guard lock(mutex_);
        world_.reset(seed);
        truth_.clear();
        mode_changes_.clear();
    }

    py::tuple truth_frames() {
        std::lock_guard lock(mutex_);
        return copy_tuple(truth_);
    }

    py::tuple mode_changes() {
        std::lock_guard lock(mutex_);
        return copy_tuple(mode_changes_);
    }

    auto access(auto operation) {
        std::lock_guard lock(mutex_);
        return operation(world_);
    }

    EventId schedule(Tick delay, std::string name, EventPriority priority, bool periodic) {
        if (name.empty()) throw std::invalid_argument("event name must not be empty");
        auto emit = [this, name = std::move(name), priority](World& world, EventId id) {
            fired_.push_back({id, world.tick(), world.time(), name, priority});
        };
        std::lock_guard lock(mutex_);
        if (periodic) return world_.schedule_periodic(delay, std::move(emit), priority);
        return world_.schedule_once(delay, std::move(emit), priority);
    }

    py::dict advance(Tick ticks, bool sample_sensors, std::optional<DeviceSchedule> schedule,
                     const std::map<DeviceKey, std::pair<double, double>>& beams) {
        Tick start, end;
        double time;
        std::uint64_t episode;
        std::vector<FiredEvent> events;
        std::vector<ObservationFrame> observations;
        std::vector<ReceiverFrame> receiver_frames;
        {
            py::gil_scoped_release release;
            std::lock_guard lock(mutex_);
            start = world_.tick();
            episode = world_.episode_id();
            fired_.clear();
            ObservationOptions options{
                .sample = sample_sensors, .capture_truth = capture_truth_,
                .schedule = std::move(schedule)};
            for (const auto& [key, angles] : beams) {
                options.beams.emplace(key, BeamPointing{angles.first, angles.second});
            }
            auto batch = world_.advance_with_observations(ticks, std::move(options));
            observations = std::move(batch.frames);
            receiver_frames = std::move(batch.receiver_frames);
            truth_ = std::move(batch.truth);
            mode_changes_ = std::move(batch.mode_changes);
            end = world_.tick();
            time = world_.time();
            events.swap(fired_);

            // Merge native scans and user callbacks in the original scheduler order.
            const auto merge_events = [&](std::size_t count) {
                if (count == 0 || count == events.size()) return;
                std::inplace_merge(events.begin(), events.begin() + count, events.end(),
                    [](const FiredEvent& a, const FiredEvent& b) {
                        return std::tie(a.tick, a.priority, a.id) < std::tie(b.tick, b.priority, b.id);
                    });
            };
            const auto named_count = events.size();
            for (const auto& frame : observations) {
                if (frame.sampled) {
                    events.push_back({frame.event_id, frame.tick, frame.time, "sensor",
                                      EventPriority::Sensor});
                }
            }
            merge_events(named_count);
            const auto scan_count = events.size();
            for (const auto& frame : receiver_frames) {
                events.push_back({frame.event_id, frame.tick, frame.time, "receiver",
                                  EventPriority::Sensor});
            }
            merge_events(scan_count);
        }
        using namespace pybind11::literals;
        return py::dict("start_tick"_a = start, "tick"_a = end, "ticks"_a = end - start,
                        "time"_a = time, "events"_a = std::move(events),
                        "episode_id"_a = episode, "observations"_a = move_tuple(observations),
                        "receiver_frames"_a = move_tuple(receiver_frames));
    }

private:
    static Scene load(const std::filesystem::path& path, std::optional<std::uint64_t> seed) {
        auto scene = SceneLoader::load(path);
        if (seed) scene.seed = *seed;
        return scene;
    }

    std::mutex mutex_;
    bool capture_truth_;
    std::vector<TruthFrame> truth_;
    std::vector<ModeEvent> mode_changes_;
    std::vector<FiredEvent> fired_;
    World world_;
};

py::tuple xyz(const Eigen::Vector3d& value) {
    return py::make_tuple(value.x(), value.y(), value.z());
}

}  // namespace

PYBIND11_MODULE(sim_engine, module) {
    module.doc() = "Synchronous fixed-step simulation and tick events";
    py::enum_<EventPriority>(module, "EventPriority")
        .value("CHANNEL", EventPriority::Channel)
        .value("SENSOR", EventPriority::Sensor)
        .value("BELIEF", EventPriority::Belief)
        .value("DECISION", EventPriority::Decision)
        .value("NORMAL", EventPriority::Normal);

    py::class_<FiredEvent>(module, "Event")
        .def_readonly("id", &FiredEvent::id)
        .def_readonly("tick", &FiredEvent::tick)
        .def_readonly("time", &FiredEvent::time)
        .def_readonly("name", &FiredEvent::name)
        .def_readonly("priority", &FiredEvent::priority);

    py::class_<DeviceSchedule>(module, "DeviceSchedule")
        .def(py::init([](const std::vector<DeviceKey>& radars,
                         const std::vector<DeviceKey>& receivers) {
            return DeviceSchedule{selection(radars), selection(receivers)};
        }), py::kw_only(), py::arg("radars") = py::tuple(), py::arg("receivers") = py::tuple())
        .def_property_readonly("radars", [](const DeviceSchedule& schedule) {
            return copy_tuple(schedule.radars);
        })
        .def_property_readonly("receivers", [](const DeviceSchedule& schedule) {
            return copy_tuple(schedule.receivers);
        });

    py::class_<ReceiverFrame>(module, "ReceiverFrame")
        .def_readonly("episode_id", &ReceiverFrame::episode_id)
        .def_readonly("tick", &ReceiverFrame::tick)
        .def_readonly("time", &ReceiverFrame::time)
        .def_readonly("platform_id", &ReceiverFrame::platform_id)
        .def_readonly("receiver_id", &ReceiverFrame::receiver_id)
        .def_readonly("channel_id", &ReceiverFrame::channel_id)
        .def_readonly("peak_gain_dbi", &ReceiverFrame::peak_gain_dbi)
        .def_property_readonly("boresight_enu", [](const ReceiverFrame& frame) -> py::object {
            if (!frame.boresight_enu) return py::none();
            return xyz(*frame.boresight_enu);
        })
        .def_property_readonly("iq", &iq_view<ReceiverFrame>)
        .def_property_readonly("iq_sample_rate_hz", [](const ReceiverFrame&) {
            return IqFormat::sample_rate_hz;
        });

    py::class_<PolarMeasurement>(module, "PolarMeasurement")
        .def_readonly("range_m", &PolarMeasurement::range_m)
        .def_readonly("azimuth_rad", &PolarMeasurement::azimuth_rad)
        .def_readonly("elevation_rad", &PolarMeasurement::elevation_rad)
        .def_readonly("radial_velocity_mps", &PolarMeasurement::radial_velocity_mps)
        .def_readonly("measured_doppler_hz", &PolarMeasurement::measured_doppler_hz)
        .def_readonly("snr_db", &PolarMeasurement::snr_db)
        .def_readonly("signal_sampled", &PolarMeasurement::signal_sampled)
        .def_property_readonly("iq", &iq_view<PolarMeasurement>)
        .def_property_readonly("iq_sample_rate_hz", [](const PolarMeasurement& m) -> py::object {
            if (m.iq.empty()) return py::none();
            return py::float_(IqFormat::sample_rate_hz);
        })
        .def_readonly("signal_class", &PolarMeasurement::signal_class);

    py::class_<RadarBeam>(module, "RadarBeam")
        .def_property_readonly("azimuth_rad", [](const RadarBeam& b) { return b.pointing.azimuth_rad; })
        .def_property_readonly("elevation_rad", [](const RadarBeam& b) { return b.pointing.elevation_rad; })
        .def_property_readonly("max_scan_rad", [](const RadarBeam& b) { return b.array.max_scan_rad; })
        .def_readonly("min_range_m", &RadarBeam::min_range_m)
        .def_readonly("max_range_m", &RadarBeam::max_range_m)
        .def_property_readonly("weights", [](const RadarBeam& b) {
            return copy_tuple(b.array.weights(b.pointing));
        })
        .def("relative_power", &RadarBeam::relative_power, py::arg("azimuth_rad"), py::arg("elevation_rad"));

    py::class_<RadarBurst>(module, "RadarBurst")
        .def_property_readonly("array_shape", [](const RadarBurst& b) -> py::object {
            if (!b.config.array) return py::none();
            return py::make_tuple(b.config.array->rows, b.config.array->columns);
        })
        .def_property_readonly("carrier_hz", [](const RadarBurst& b) { return b.config.carrier_hz; })
        .def_property_readonly("prf_hz", [](const RadarBurst& b) { return b.config.prf_hz; })
        .def_property_readonly("sample_rate_hz", [](const RadarBurst& b) { return b.config.sample_rate_hz; })
        .def_property_readonly("bandwidth_hz", [](const RadarBurst& b) { return b.config.bandwidth_hz; })
        .def_property_readonly("pulse_samples", [](const RadarBurst& b) { return b.config.pulse_samples; })
        .def_property_readonly("iq", [](py::object self) {
            const auto& b = self.cast<const RadarBurst&>();
            const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(b.config.channels()),
                                                  static_cast<py::ssize_t>(b.config.pulses),
                                                  static_cast<py::ssize_t>(b.config.fast_samples)};
            py::array_t<std::complex<float>> cube(shape, b.iq.data(), self);
            cube.attr("setflags")(false);
            return cube;
        });

    py::class_<ObservationFrame>(module, "ObservationFrame")
        .def_readonly("episode_id", &ObservationFrame::episode_id)
        .def_readonly("tick", &ObservationFrame::tick)
        .def_readonly("time", &ObservationFrame::time)
        .def_readonly("platform_id", &ObservationFrame::platform_id)
        .def_readonly("sensor_id", &ObservationFrame::sensor_id)
        .def_readonly("sampled", &ObservationFrame::sampled)
        .def_readonly("velocity_period_mps", &ObservationFrame::velocity_period_mps)
        .def_readonly("beam", &ObservationFrame::beam)
        .def_property_readonly("radar_burst", [](const ObservationFrame& frame) -> const RadarBurst* {
            return frame.radar_burst.get();
        }, py::return_value_policy::reference_internal)
        .def_property_readonly("platform_velocity_mps", [](const ObservationFrame& frame) -> py::object {
            if (!frame.sampled) return py::none();
            return xyz(frame.platform_velocity_mps);
        })
        .def_property_readonly("origin_m", [](const ObservationFrame& frame) -> py::object {
            if (!frame.sampled) return py::none();
            return xyz(frame.origin_m);
        })
        .def_property_readonly("sensor_to_enu", [](const ObservationFrame& frame) -> py::object {
            if (!frame.sampled) return py::none();
            const auto& r = frame.sensor_to_enu;
            return py::make_tuple(xyz(r.row(0).transpose()), xyz(r.row(1).transpose()),
                                  xyz(r.row(2).transpose()));
        })
        .def_property_readonly("measurements",
                               &child_views<ObservationFrame, &ObservationFrame::measurements>);

    py::class_<Entity>(module, "EntitySnapshot")
        .def_readonly("id", &Entity::id)
        .def_readonly("name", &Entity::name)
        .def_readonly("platform_type", &Entity::platform_type)
        .def_readonly("group", &Entity::group)
        .def_property_readonly("transmitter_count", &Entity::transmitter_count)
        .def_property_readonly("receiver_count", &Entity::receiver_count)
        .def_property_readonly("position", [](const Entity& e) { return xyz(e.position); })
        .def_property_readonly("velocity", [](const Entity& e) { return xyz(e.velocity); })
        .def_property_readonly("attitude", [](const Entity& e) { return xyz(e.attitude()); });

    py::class_<WorldSnapshot>(module, "WorldSnapshot")
        .def_readonly("tick", &WorldSnapshot::tick)
        .def_readonly("time", &WorldSnapshot::time)
        .def_property_readonly("entities", &child_views<WorldSnapshot, &WorldSnapshot::entities>);

    py::class_<ModeEvent>(module, "ModeEvent")
        .def_readonly("tick", &ModeEvent::tick)
        .def_readonly("entity_id", &ModeEvent::entity_id)
        .def_readonly("mode", &ModeEvent::mode);

    py::class_<TruthFrame>(module, "TruthFrame")
        .def_readonly("source_ids_available", &TruthFrame::source_ids_available)
        .def_readonly("episode_id", &TruthFrame::episode_id)
        .def_readonly("tick", &TruthFrame::tick)
        .def_readonly("time", &TruthFrame::time)
        .def_readonly("platform_id", &TruthFrame::platform_id)
        .def_readonly("sensor_id", &TruthFrame::sensor_id)
        .def_property_readonly("emitter_modes", [](const TruthFrame& frame) {
            py::dict result;
            for (const auto& entity : frame.entities) {
                const auto mode = entity.emitter_mode_at(frame.tick);
                if (!mode.empty()) result[py::int_(entity.id)] = mode;
            }
            return result;
        })
        .def_property_readonly("entities", &child_views<TruthFrame, &TruthFrame::entities>)
        .def_property_readonly("source_ids", [](const TruthFrame& frame) {
            py::tuple result(frame.source_ids.size());
            for (std::size_t i = 0; i < frame.source_ids.size(); ++i) {
                result[i] = py::cast(frame.source_ids[i]);
            }
            return result;
        });

    py::class_<PythonWorld>(module, "World")
        .def(py::init<const std::filesystem::path&, std::optional<std::uint64_t>, bool>(),
             py::arg("scene"), py::arg("seed") = py::none(),
             py::kw_only(), py::arg("capture_truth").noconvert() = false)
        .def("advance", &PythonWorld::advance, py::arg("ticks") = 1,
             py::kw_only(), py::arg("sample_sensors").noconvert() = true,
             py::arg("schedule") = py::none(), py::arg("beams") = py::dict())
        .def("reset", &PythonWorld::reset, py::arg("seed") = py::none())
        .def("truth_frames", &PythonWorld::truth_frames)
        .def("mode_changes", &PythonWorld::mode_changes)
        .def("schedule_once", [](PythonWorld& self, Tick delay, std::string name, EventPriority p) {
            return self.schedule(delay, std::move(name), p, false);
        }, py::arg("delay"), py::arg("name"), py::arg("priority") = EventPriority::Normal)
        .def("schedule_periodic", [](PythonWorld& self, Tick period, std::string name, EventPriority p) {
            return self.schedule(period, std::move(name), p, true);
        }, py::arg("period"), py::arg("name"), py::arg("priority") = EventPriority::Normal)
        .def("cancel_event", [](PythonWorld& self, EventId id) {
            return self.access([&](World& w) { return w.cancel_event(id); });
        })
        .def("snapshot", [](PythonWorld& self) {
            return self.access([](World& w) { return w.snapshot(); });
        })
        .def("finish_recording", [](PythonWorld& self) {
            self.access([](World& w) { w.finish_recording(); });
        })
        .def_property_readonly("tick", [](PythonWorld& self) {
            return self.access([](World& w) { return w.tick(); });
        })
        .def_property_readonly("time", [](PythonWorld& self) {
            return self.access([](World& w) { return w.time(); });
        })
        .def_property_readonly("dt", [](PythonWorld& self) {
            return self.access([](World& w) { return w.dt(); });
        })
        .def_property_readonly("seed", [](PythonWorld& self) {
            return self.access([](World& w) { return w.seed(); });
        })
        .def_property_readonly("pending_event_count", [](PythonWorld& self) {
            return self.access([](World& w) { return w.pending_event_count(); });
        });
}
