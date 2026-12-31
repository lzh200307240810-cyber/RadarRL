#include "devices/device_system.h"

#include "channel/baseband.h"
#include "core/world.h"
#include "physics/rotation.h"

#include <random>
#include <utility>

namespace sim {
namespace {

enum class Stream : std::uint32_t { Noise, Link, SectorLink };

// The receiver noise stream is independent of the number and ordering of sources.
std::mt19937_64 generator(std::uint64_t seed, Tick tick, EntityId host, DeviceId rx,
                          Stream stream, EntityId source = 0, DeviceId tx = 0) {
    using Word = std::uint32_t;
    const auto t = static_cast<std::uint64_t>(tick);
    std::seed_seq key{Word(seed), Word(seed >> 32), Word(t), Word(t >> 32),
                      Word(host), Word(host >> 32), Word(rx), Word(rx >> 32), Word(stream),
                      Word(source), Word(source >> 32), Word(tx), Word(tx >> 32)};
    return std::mt19937_64(key);
}

struct Pose {
    Eigen::Vector3d origin;
    Eigen::Vector3d axis;
};

Pose pose(const Entity& host, const DeviceMount& mount, bool directional = false) {
    const auto body = rotation(host.attitude());
    return {host.position + body * mount.offset_m,
            body * rotation(mount.attitude).col(directional ? 0 : 2)};
}

}  // namespace

DeviceSystem::DeviceSystem(const EntityManager& entities, EventManager& events, double dt)
    : entities_(entities), events_(events), dt_(dt) {}

DeviceSystem::~DeviceSystem() {
    clear();
}

const Entity& DeviceSystem::host(EntityId id) const {
    return entities_.ordered_[entities_.index_of(id)];
}

void DeviceSystem::begin_interval(bool collect, std::optional<DeviceSelection> selected) {
    collect_ = collect;
    selected_ = std::move(selected);
    frames_.clear();
}

void DeviceSystem::reset() {
    clear();
    begin_interval(false);
    for (const auto& entity : entities_.ordered_) attach(entity.id, 0);
}

void DeviceSystem::attach(EntityId platform, Tick now) {
    const auto& entity = host(platform);
    for (const auto& mount : entity.transmitters()) {
        if (!mount.enabled) continue;
        const Tick period = period_ticks(mount.update_period_s, dt_);
        const Tick previous = now - now % period;
        auto& tx = transmitters_.emplace_back(Tx{platform, mount, 0, std::nullopt});
        // Rebuild the held signal at the last grid point, including tick zero.
        update(tx, previous);
        tx.event = events_.schedule_periodic(previous, period, [this, &tx](World& world, EventId) {
            update(tx, world.tick());
        }, EventPriority::Channel);
    }
    for (const auto& mount : entity.receivers()) {
        if (!mount.enabled) continue;
        const Tick period = period_ticks(mount.update_period_s, dt_);
        const Tick previous = now - now % period;
        auto& rx = receivers_.emplace_back(Rx{platform, mount, 0, std::nullopt});
        rx.event = events_.schedule_periodic(previous, period, [this, &rx](World& world, EventId) {
            // Keep the deadline even when idle. Skip link synthesis and receiver noise.
            if (!selected_ || selected_->contains({rx.platform, rx.mount.id})) {
                sample(rx, world);
            }
        }, EventPriority::Sensor);
    }
}

void DeviceSystem::update(Tx& tx, Tick tick) {
    const auto mode = host(tx.platform).transmitter_mode_at(tx.mount, tick);
    tx.signal.emplace(tx.mount.transmitter.emit(mode));
}

void DeviceSystem::sample(Rx& rx, const World& world) {
    const auto& receiver = rx.mount.receiver;
    const auto& platform = host(rx.platform);
    const bool sector = receiver.antenna.pattern == Antenna::Pattern::CosineSquared;
    const auto antenna = pose(platform, rx.mount, sector);
    IqEnvelope input{};
    for (const auto& tx : transmitters_) {
        if (tx.platform == rx.platform || tx.mount.channel_id != rx.mount.channel_id ||
            tx.signal->signal_power == 0) continue;
        const auto& source = host(tx.platform);
        const auto emitting = pose(source, tx.mount);
        const bool coherent = tx.signal->carrier_hz > 0;
        // Co-located sectors on the same band see the same fading and pulse offset.
        // Keep the noise below independent and invariant to the selected subset.
        auto rng = generator(world.seed(), coherent ? 0 : world.tick(), rx.platform,
                             sector ? rx.mount.channel_id : rx.mount.id,
                             sector ? Stream::SectorLink : Stream::Link, tx.platform, tx.mount.id);
        const IqLink link{emitting.origin - antenna.origin, source.velocity - platform.velocity,
                          coherent ? rng() : 0, emitting.axis, antenna.axis};
        const auto contribution = link_envelope(*tx.signal, tx.mount.transmitter.antenna,
                                                receiver.antenna, link, rng);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] += contribution[i];
    }
    auto noise = generator(world.seed(), world.tick(), rx.platform, rx.mount.id, Stream::Noise);
    rx.latest.emplace(ReceiverFrame{world.episode_id(), world.tick(), world.time(), rx.platform,
                                    rx.mount.id, receiver.sample(input, noise), rx.event,
                                    rx.mount.channel_id, sector ? std::optional{antenna.axis} : std::nullopt,
                                    receiver.antenna.peak_gain_dbi});
    if (collect_) frames_.push_back(*rx.latest);
}

void DeviceSystem::detach(EntityId platform) {
    const auto remove = [&](const auto& entry) {
        if (entry.platform != platform) return false;
        events_.cancel(entry.event);
        return true;
    };
    transmitters_.remove_if(remove);
    receivers_.remove_if(remove);
}

void DeviceSystem::clear() {
    for (const auto& tx : transmitters_) events_.cancel(tx.event);
    for (const auto& rx : receivers_) events_.cancel(rx.event);
    transmitters_.clear();
    receivers_.clear();
}

std::vector<ReceiverFrame> DeviceSystem::latest_frames() const {
    std::vector<ReceiverFrame> result;
    for (const auto& rx : receivers_) {
        if (rx.latest) result.push_back(*rx.latest);
    }
    return result;
}

}  // namespace sim
