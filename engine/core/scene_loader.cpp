#include "core/scene_loader.h"

#include "core/scene_json.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace sim {
namespace detail {

Json vector_json(const Eigen::Vector3d& v) {
    return {v.x(), v.y(), v.z()};
}

void write_modes(Json& object, const std::vector<ModeChange>& modes) {
    for (const auto& change : modes) {
        object["emitter_modes"].push_back({{"tick", change.tick}, {"mode", change.mode}});
    }
}

Json device_json(const DeviceMount& mount, const Antenna& antenna) {
    return {{"id", mount.id}, {"enabled", mount.enabled}, {"channel_id", mount.channel_id},
            {"update_period_s", mount.update_period_s}, {"offset_m", vector_json(mount.offset_m)},
            {"attitude", vector_json(mount.attitude)}, {"peak_gain_dbi", antenna.peak_gain_dbi}};
}

Json entity_json(const Entity& entity) {
    Json sensors = Json::array();
    for (const auto& mount : entity.sensors()) {
        sensors.push_back({
            {"id", mount.id}, {"type", mount.type}, {"enabled", mount.enabled},
            {"offset_m", vector_json(mount.offset_m)}, {"attitude", vector_json(mount.attitude)},
            {"update_period_s", mount.update_period_s}
        });
        // Omit default settings to preserve equality with older schema-2 checkpoints.
        const auto& radar = mount.radar;
        if (radar != RadarConfig{}) {
            sensors.back()["radar"] = {
                {"detection_probability", radar.detection_probability},
                {"range_std_m", radar.range_std_m},
                {"azimuth_std_rad", radar.azimuth_std_rad},
                {"elevation_std_rad", radar.elevation_std_rad},
                {"false_alarms_per_scan", radar.false_alarms_per_scan},
                {"false_alarm_max_range_m", radar.false_alarm_max_range_m}
            };
            if (!radar.mode_receiver.empty()) {
                sensors.back()["radar"]["mode_receiver"] = radar.mode_receiver;
            }
            if (radar.no_signal_class) {
                sensors.back()["radar"]["no_signal_class"] = *radar.no_signal_class;
            }
            if (radar.iq_receiver) {
                sensors.back()["radar"]["iq_receiver"] = {
                    {"signal_power", radar.iq_receiver->signal_power},
                    {"noise_power", radar.iq_receiver->noise_power}
                };
                auto& receiver = sensors.back()["radar"]["iq_receiver"];
                const auto& iq = *radar.iq_receiver;
                if (iq.carrier_hz != 0) receiver["carrier_hz"] = iq.carrier_hz;
                if (iq.tx_peak_gain_dbi != Antenna::default_peak_gain_dbi)
                    receiver["tx_peak_gain_dbi"] = iq.tx_peak_gain_dbi;
                if (iq.rx_peak_gain_dbi != Antenna::default_peak_gain_dbi)
                    receiver["rx_peak_gain_dbi"] = iq.rx_peak_gain_dbi;
            }
            if (radar.pulse_doppler) {
                const auto& pd = *radar.pulse_doppler;
                sensors.back()["radar"]["pulse_doppler"] = {
                    {"carrier_hz", pd.carrier_hz}, {"sample_rate_hz", pd.sample_rate_hz},
                    {"bandwidth_hz", pd.bandwidth_hz}, {"prf_hz", pd.prf_hz},
                    {"pulses", pd.pulses}, {"fast_samples", pd.fast_samples},
                    {"pulse_samples", pd.pulse_samples}, {"peak_power_w", pd.peak_power_w},
                    {"antenna_gain_dbi", pd.antenna_gain_dbi},
                    {"noise_figure_db", pd.noise_figure_db}, {"cell_pfa", pd.cell_pfa},
                    {"retain_iq", pd.retain_iq}
                };
                if (pd.array) {
                    sensors.back()["radar"]["pulse_doppler"]["array"] = {
                        {"rows", pd.array->rows}, {"columns", pd.array->columns},
                        {"max_scan_rad", pd.array->max_scan_rad},
                        {"element_power_exponent", pd.array->element_power_exponent},
                        {"front_to_back_db", pd.array->front_to_back_db}
                    };
                }
            }
        }
    }
    Json result{
        {"id", entity.id}, {"name", entity.name}, {"platform_type", entity.platform_type},
        {"group", entity.group}, {"model", entity.model}, {"mass_kg", entity.mass_kg},
        {"dimensions_m", vector_json(entity.dimensions_m)}, {"position", vector_json(entity.position)},
        {"velocity", vector_json(entity.velocity)}, {"attitude", vector_json(entity.attitude())},
        {"sensors", std::move(sensors)}
    };
    if (entity.rcs_m2 != 1.0) result["rcs_m2"] = entity.rcs_m2;
    write_modes(result, entity.emitter_modes);
    // Older checkpoints omit both arrays when there are no separate devices.
    for (const auto& mount : entity.transmitters()) {
        auto device = device_json(mount, mount.transmitter.antenna);
        device["signal_power"] = mount.transmitter.signal_power;
        device["carrier_hz"] = mount.transmitter.carrier_hz;
        write_modes(device, mount.emitter_modes);
        result["transmitters"].push_back(std::move(device));
    }
    for (const auto& mount : entity.receivers()) {
        auto device = device_json(mount, mount.receiver.antenna);
        device["noise_power"] = mount.receiver.noise_power;
        if (mount.receiver.antenna.pattern == Antenna::Pattern::CosineSquared) {
            device["pattern"] = "cosine_squared";
        }
        result["receivers"].push_back(std::move(device));
    }
    return result;
}

Json entities_json(const std::vector<Entity>& entities) {
    Json result = Json::array();
    for (const auto& entity : entities) result.push_back(entity_json(entity));
    return result;
}

double read_number(const Json& value, const std::string& field) {
    if (!value.is_number() || !std::isfinite(value.get<double>())) {
        throw std::invalid_argument(field + " must be finite and numeric");
    }
    return value.get<double>();
}

std::uint64_t read_uint(const Json& value, const std::string& field) {
    if (!value.is_number_unsigned()) {
        throw std::invalid_argument(field + " must be an unsigned 64-bit integer");
    }
    return value.get<std::uint64_t>();
}

std::string read_string(const Json& value, const std::string& field) {
    if (!value.is_string()) {
        throw std::invalid_argument(field + " must be a string");
    }
    return value.get<std::string>();
}

Eigen::Vector3d read_vector(const Json& value, const std::string& field) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument(field + " must be an array of three numbers");
    }
    Eigen::Vector3d result;
    for (std::size_t i = 0; i < 3; ++i) {
        result[i] = read_number(value[i], field + "[" + std::to_string(i) + "]");
    }
    return result;
}

// Keep the C++ defaults when a field is absent. Explicit nulls are invalid.
void optional_field(const Json& object, const char* key, auto& target, auto read) {
    const auto it = object.find(key);
    if (it != object.end()) target = read(*it, key);
}

PulseDopplerConfig read_pulse_doppler(const Json& object) {
    if (!object.is_object()) throw std::invalid_argument("pulse_doppler must be an object");
    PulseDopplerConfig pd;
    optional_field(object, "carrier_hz", pd.carrier_hz, read_number);
    optional_field(object, "sample_rate_hz", pd.sample_rate_hz, read_number);
    optional_field(object, "bandwidth_hz", pd.bandwidth_hz, read_number);
    optional_field(object, "prf_hz", pd.prf_hz, read_number);
    optional_field(object, "pulses", pd.pulses, read_uint);
    optional_field(object, "fast_samples", pd.fast_samples, read_uint);
    optional_field(object, "pulse_samples", pd.pulse_samples, read_uint);
    optional_field(object, "peak_power_w", pd.peak_power_w, read_number);
    optional_field(object, "antenna_gain_dbi", pd.antenna_gain_dbi, read_number);
    optional_field(object, "noise_figure_db", pd.noise_figure_db, read_number);
    optional_field(object, "cell_pfa", pd.cell_pfa, read_number);
    if (object.contains("array")) {
        const auto& array = object.at("array");
        if (!array.is_object() || !array.contains("rows") || !array.contains("columns")) {
            throw std::invalid_argument("array requires rows and columns");
        }
        pd.array = PlanarArray{read_uint(array.at("rows"), "rows"),
                               read_uint(array.at("columns"), "columns")};
        optional_field(array, "max_scan_rad", pd.array->max_scan_rad, read_number);
        optional_field(array, "element_power_exponent", pd.array->element_power_exponent, read_number);
        optional_field(array, "front_to_back_db", pd.array->front_to_back_db, read_number);
    }
    if (object.contains("retain_iq")) {
        const auto& value = object.at("retain_iq");
        if (!value.is_boolean()) throw std::invalid_argument("retain_iq must be boolean");
        pd.retain_iq = value.get<bool>();
    }
    return pd;
}

void read_sensors(Entity& entity, const Json& sensors) {
    if (!sensors.is_array()) throw std::invalid_argument("sensors must be an array");
    for (std::size_t i = 0; i < sensors.size(); ++i) {
        const auto& item = sensors[i];
        try {
            if (!item.is_object()) throw std::invalid_argument("expected a sensor object");
            SensorMount mount;
            mount.id = i;
            optional_field(item, "id", mount.id, read_uint);
            optional_field(item, "type", mount.type, read_string);
            optional_field(item, "offset_m", mount.offset_m, read_vector);
            optional_field(item, "attitude", mount.attitude, read_vector);
            optional_field(item, "update_period_s", mount.update_period_s, read_number);
            if (item.contains("radar")) {
                const auto& config = item.at("radar");
                if (mount.type != "radar" || !config.is_object()) {
                    throw std::invalid_argument("radar must be an object on a radar mount");
                }
                auto& radar = mount.radar;
                optional_field(config, "pulse_doppler", radar.pulse_doppler,
                    [](const Json& v, const auto&) { return read_pulse_doppler(v); });
                optional_field(config, "detection_probability", radar.detection_probability, read_number);
                optional_field(config, "range_std_m", radar.range_std_m, read_number);
                optional_field(config, "azimuth_std_rad", radar.azimuth_std_rad, read_number);
                optional_field(config, "elevation_std_rad", radar.elevation_std_rad, read_number);
                optional_field(config, "false_alarms_per_scan", radar.false_alarms_per_scan, read_number);
                optional_field(config, "false_alarm_max_range_m", radar.false_alarm_max_range_m, read_number);
                optional_field(config, "no_signal_class", radar.no_signal_class, read_uint);
                if (config.contains("iq_receiver")) {
                    const auto& receiver = config.at("iq_receiver");
                    if (!receiver.is_object()) throw std::invalid_argument("iq_receiver must be an object");
                    auto& iq = radar.iq_receiver.emplace();
                    optional_field(receiver, "signal_power", iq.signal_power, read_number);
                    optional_field(receiver, "noise_power", iq.noise_power, read_number);
                    optional_field(receiver, "carrier_hz", iq.carrier_hz, read_number);
                    optional_field(receiver, "tx_peak_gain_dbi", iq.tx_peak_gain_dbi, read_number);
                    optional_field(receiver, "rx_peak_gain_dbi", iq.rx_peak_gain_dbi, read_number);
                }
                if (config.contains("mode_receiver")) {
                    const auto& rows = config.at("mode_receiver");
                    if (!rows.is_object() || rows.empty()) {
                        throw std::invalid_argument("mode_receiver must contain probability rows");
                    }
                    for (auto row = rows.begin(); row != rows.end(); ++row) {
                        if (!row->is_array()) throw std::invalid_argument("invalid mode_receiver row");
                        auto& probabilities = radar.mode_receiver[row.key()];
                        for (const auto& p : *row) probabilities.push_back(read_number(p, "mode_receiver"));
                    }
                }
            }
            if (item.contains("enabled")) {
                const auto& enabled = item.at("enabled");
                if (!enabled.is_boolean()) throw std::invalid_argument("enabled must be boolean");
                mount.enabled = enabled.get<bool>();
            }
            entity.mount_sensor(std::move(mount));
        } catch (const std::exception& error) {
            throw std::invalid_argument("sensors[" + std::to_string(i) + "]: " + error.what());
        }
    }
}

std::vector<ModeChange> read_modes(const Json& changes) {
    if (!changes.is_array()) throw std::invalid_argument("emitter_modes must be an array");
    std::vector<ModeChange> modes;
    for (const auto& change : changes) {
        const auto tick = read_uint(change.at("tick"), "emitter_modes.tick");
        if (tick > std::numeric_limits<std::int64_t>::max()) {
            throw std::invalid_argument("emitter_modes tick out of range");
        }
        modes.push_back({static_cast<std::int64_t>(tick), read_string(change.at("mode"), "mode")});
    }
    return modes;
}

template<class Mount>
void read_devices(Entity& entity, const Json& object, const std::string& field) {
    if (!object.contains(field)) return;
    const auto& devices = object.at(field);
    if (!devices.is_array()) throw std::invalid_argument(field + " must be an array");
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& item = devices[i];
        try {
            if (!item.is_object()) throw std::invalid_argument("expected a device object");
            Mount mount;
            mount.id = i;
            optional_field(item, "id", mount.id, read_uint);
            optional_field(item, "channel_id", mount.channel_id, read_uint);
            optional_field(item, "offset_m", mount.offset_m, read_vector);
            optional_field(item, "attitude", mount.attitude, read_vector);
            optional_field(item, "update_period_s", mount.update_period_s, read_number);
            if (item.contains("enabled")) {
                const auto& enabled = item.at("enabled");
                if (!enabled.is_boolean()) throw std::invalid_argument("enabled must be boolean");
                mount.enabled = enabled.get<bool>();
            }
            if constexpr (std::is_same_v<Mount, TransmitterMount>) {
                auto& tx = mount.transmitter;
                optional_field(item, "signal_power", tx.signal_power, read_number);
                optional_field(item, "carrier_hz", tx.carrier_hz, read_number);
                optional_field(item, "peak_gain_dbi", tx.antenna.peak_gain_dbi, read_number);
                if (item.contains("emitter_modes")) mount.emitter_modes = read_modes(item.at("emitter_modes"));
                entity.mount_transmitter(std::move(mount));
            } else {
                auto& rx = mount.receiver;
                optional_field(item, "noise_power", rx.noise_power, read_number);
                optional_field(item, "peak_gain_dbi", rx.antenna.peak_gain_dbi, read_number);
                if (item.contains("pattern")) {
                    const auto name = read_string(item.at("pattern"), "pattern");
                    if (name == "cosine_squared") rx.antenna.pattern = Antenna::Pattern::CosineSquared;
                    else if (name != "dipole") throw std::invalid_argument("unknown receiver pattern");
                }
                entity.mount_receiver(std::move(mount));
            }
        } catch (const std::exception& error) {
            throw std::invalid_argument(field + "[" + std::to_string(i) + "]: " + error.what());
        }
    }
}

Entity read_entity(const Json& item) {
    if (!item.is_object()) throw std::invalid_argument("expected an entity object");
    Entity entity;
    entity.id = read_uint(item.at("id"), "id");
    entity.name = read_string(item.at("name"), "name");
    entity.position = read_vector(item.at("position"), "position");
    entity.velocity = read_vector(item.at("velocity"), "velocity");
    if (item.contains("attitude")) {
        entity.set_attitude(read_vector(item.at("attitude"), "attitude"));
    }
    optional_field(item, "platform_type", entity.platform_type, read_string);
    optional_field(item, "group", entity.group, read_string);
    optional_field(item, "model", entity.model, read_string);
    optional_field(item, "dimensions_m", entity.dimensions_m, read_vector);
    optional_field(item, "mass_kg", entity.mass_kg, read_number);
    optional_field(item, "rcs_m2", entity.rcs_m2, read_number);
    if (item.contains("emitter_modes")) entity.emitter_modes = read_modes(item.at("emitter_modes"));
    read_devices<TransmitterMount>(entity, item, "transmitters");
    read_devices<ReceiverMount>(entity, item, "receivers");
    if (item.contains("sensors")) read_sensors(entity, item.at("sensors"));
    entity.validate();
    return entity;
}

void read_recording(const Json& value, RecordingConfig& config) {
    if (!value.is_object()) throw std::invalid_argument("recording must be an object");
    if (value.contains("enabled")) {
        const auto& enabled = value.at("enabled");
        if (!enabled.is_boolean()) throw std::invalid_argument("recording.enabled must be boolean");
        config.enabled = enabled.get<bool>();
    }
    auto positive = [&](const char* key, auto& target) {
        if (!value.contains(key)) return;
        const auto field = std::string("recording.") + key;
        const auto n = read_uint(value.at(key), field);
        using T = std::remove_reference_t<decltype(target)>;
        if (n == 0 || n > std::numeric_limits<T>::max()) {
            throw std::invalid_argument(field + " must be a positive integer in range");
        }
        target = static_cast<T>(n);
    };
    positive("sample_every_ticks", config.sample_every_ticks);
    positive("checkpoint_every_ticks", config.checkpoint_every_ticks);
    positive("queue_capacity", config.queue_capacity);
}

Scene parse_scene(const Json& root, bool archived) {
    if (!root.is_object()) throw std::invalid_argument("expected a scene object");
    Scene scene;
    scene.dt = read_number(root.at("dt"), "dt");
    if (scene.dt <= 0) throw std::invalid_argument("dt must be positive");
    optional_field(root, "name", scene.name, read_string);
    optional_field(root, "description", scene.description, read_string);
    optional_field(root, "seed", scene.seed, read_uint);
    if (!archived && root.contains("recording")) read_recording(root.at("recording"), scene.recording);

    const auto& entities = root.at("entities");
    if (!entities.is_array()) throw std::invalid_argument("entities must be an array");
    scene.entities.reserve(entities.size());
    std::unordered_set<EntityId> ids;
    for (std::size_t i = 0; i < entities.size(); ++i) {
        try {
            auto entity = read_entity(entities[i]);
            if (!archived && entity.name.empty()) throw std::invalid_argument("name must not be empty");
            if (!ids.insert(entity.id).second) {
                throw std::invalid_argument("duplicate entity ID " + std::to_string(entity.id));
            }
            scene.entities.push_back(std::move(entity));
        } catch (const std::exception& error) {
            throw std::invalid_argument("entities[" + std::to_string(i) + "]: " + error.what());
        }
    }
    return scene;
}

}  // namespace detail

Scene SceneLoader::load(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open scene: " + path.string());
    try {
        return load(input);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

Scene SceneLoader::load(std::istream& input) {
    try {
        return detail::parse_scene(detail::Json::parse(input));
    } catch (const std::exception& error) {
        throw std::runtime_error(error.what());
    }
}

}  // namespace sim
