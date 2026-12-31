# 仿真时钟、实体与雷达

## 核心约定

- `engine/core/scene.h` 定义初始场景，`engine/core/scene_loader.h` 提供文件及输入流加载接口。
- `engine/core/world.h` 定义时钟和世界接口。时间由整数步数乘以固定步长得到，只有调用 `advance()` 才推进。
- `engine/entities/entity.h` 使用右手 ENU 坐标，三个轴依次向东、向北、向上。位置和速度使用双精度。
- `engine/physics/motion_model.h` 每步执行 `position += velocity * dt`。
- `entity(id)` 返回副本。`snapshot()` 保存只读状态，后续步进和 `reset()` 不影响已保存的快照。
- `SimulationRunner` 独占一个 `World`，使用互斥锁保护步进、控制操作和快照。调用 `start()` 启动线程，暂停后可用 `step()` 单步，`resume()` 继续。`stop()` 等待线程退出，保留最后的状态。同步计算可直接调用 `World::advance()`。
- `SimulationScheduler` 用单调时钟计算每一步的截止时间。暂停期间不计时，恢复或改变倍率时从当前步重新计时。计算落后时逐步追赶，物理步长保持不变。持续超载时仿真会落后于现实时间。

## 选择场景

默认加载 [scenes/multi_target.json](../scenes/multi_target.json)。修改 JSON 后保存并重新启动程序即可生效，无需重新编译。运行中的 `R` 键恢复启动时的场景，不会重新读取文件。

在项目根目录执行以下命令。第一条启动单实体实时仿真，第二条按场景步长同步推进 1000 步后退出。

```powershell
.\build\sim_demo.exe --scene scenes/single_target.json
.\build\sim_demo.exe --scene scenes/motion_test.json --batch
```

### JSON 字段

使用 UTF-8 编码。场景必填 `dt`（正数，秒）和 `entities`（数组，可为空）。可选的 `name` 和 `description` 默认为空字符串，`seed` 为无符号 64 位整数，默认 0。当前匀速模型不消耗随机数。

每个实体必填唯一的非负整数 `id`、非空字符串 `name`、三维位置 `position`（米）和速度 `velocity`（米/秒）。最小示例见 [single_target.json](../scenes/single_target.json)。其余字段可省略。

| 实体字段 | 默认值 | 含义 |
|---|---|---|
| `attitude` | `[0,0,0]` | 横滚、俯仰、偏航，单位为弧度 |
| `platform_type` | `"generic"` | 自定义平台类型，例如 `fixed_wing`、`multirotor` |
| `group` | `"neutral"` | 平台所属分组 |
| `model` | `""` | 用于显示的模型标识 |
| `dimensions_m` | `[0,0,0]` | 沿机体 X、Y、Z 轴的尺寸，单位为米 |
| `mass_kg` | `0` | 质量，单位为千克。尺寸和质量均非负，0 表示未指定 |
| `sensors` | `[]` | 传感器挂载配置列表 |
| `transmitters`、`receivers` | `[]` | 按各自周期工作的收发设备 |
| `emitter_modes` | `[]` | 外部辐射源工作模式时间表，每项含 `tick` 和非空字符串 `mode` |

`sensors` 中每个挂载项的字段均可省略。`id` 默认为数组下标（从 0 开始），在同一实体上必须唯一。`type` 默认为 `"generic"`，`enabled` 默认为 `false`，`update_period_s` 默认为 `0.05` 秒且必须大于零。`offset_m` 和 `attitude` 分别表示相对机体的位置和姿态，均默认 `[0,0,0]`。

平台类型、尺寸、质量不改变匀速运动。`sensors` 数组中仅为已启用的 `radar` 挂载创建采样任务，其他类型保留配置。

### 独立收发设备

在实体上配置 `transmitters` 和 `receivers` 数组。运行[示例场景](../scenes/independent_devices.json)后，末尾会显示两台接收机各自最新的采样步数和样本量。

```powershell
.\build\sim_demo.exe --scene scenes/independent_devices.json --batch
```

| 字段 | 默认值 | 作用 |
|---|---|---|
| `id`、`enabled` | 数组下标、`true` | 同一平台同类设备 ID 唯一。禁用时保留配置，不注册任务 |
| `channel_id` | `0` | 同一逻辑通道上的不同平台可相互收发，不接收本机信号 |
| `update_period_s` | `0.05` | 启用时必须为 `dt` 的正整数倍 |
| `offset_m`、`attitude` | `[0,0,0]` | 机体系位置及横滚、俯仰、偏航，单位为米和弧度 |
| `peak_gain_dbi` | 约 1.76 | 各台设备的天线峰值增益 |
| 发射机 `signal_power`、`carrier_hz` | `0.1`、`0` | 发射功率和载频。正载频启用单程传播 |
| 发射机 `emitter_modes` | 继承实体时间表 | 非空时覆盖实体时间表。首项从第 0 步开始，双方均为空时静默 |
| 接收机 `noise_power` | `1.0` | 每个复采样点的噪声功率，须为正数 |
| 接收机 `pattern` | `"dipole"` | 偶极子以局部 +Z 为轴。选 `"cosine_squared"` 时以前向 +X 为主轴，半功率波束宽度 90°，背向增益为零 |

[联合场景](../scenes/array_station.json)中，平台 1 只有一部主动雷达，阵元不单独调度。八台同址接收机分别使用 ID 1 至 8，指向从机体 +X 起绕 +Z 每隔 45° 分布。它们共享逻辑通道 7。同平台、同通道的定向接收机对每个发射源共享衰落和初始循环时移，接收机热噪声独立。此模型适用于近似共址的扇区天线。

所有设备共用世界时钟。发射机从第 0 步初始化，在每个到期步读取时间表，两次更新之间保持原波形。接收机在首个周期结束时开始采样。同一步内先更新发射机，再采样接收机。示例中通道 7 的模式在第 5 步请求切换，发射周期为 4 步，因此第 8 步采样才反映新模式。

C++ 可在创建实体前调用 `mount_transmitter()` 和 `mount_receiver()`。运行中新增实体按回合第 0 步对齐，删除实体会注销任务。回放从检查点按最近一次到期步重建发射状态，再按种子重算后续信号。SQLite 保存设备配置和场景编辑，不逐帧保存独立接收机的原始 I/Q。

`World::latest_receiver_frames()` 和 `SimulationRunner::latest_receiver_frames()` 返回每台接收机最近一次采样的副本。`World::advance_with_observations()` 的 `receiver_frames` 留下本次推进内的所有采样。详见 [Python 读取示例](observations.md#独立接收帧)。

### 单次推进的设备调度

对已加载 `independent_devices.json` 的世界，下面的指令只让平台 1 的雷达 1 和接收机 2 采样 10 步，然后全部停采 10 步。

```cpp
sim::DeviceSchedule plan{.radars = {{1, 1}}, .receivers = {{1, 2}}};
auto selected = world.advance_with_observations(10, {.schedule = plan});
auto idle = world.advance_with_observations(10, {.schedule = sim::DeviceSchedule{}});
```

每次调用独立选择设备。省略 `schedule` 时恢复默认行为，`sample` 只控制雷达。显式计划与 `sample=false` 互斥。引擎在推进前检查设备是否已启用并注册。停采期间保留最近一次真实采样结果，时钟、运动、发射机和周期任务照常推进。计划属于外部决策，SQLite 回放不会自动重放这些动作。

### C++ 姿态和挂载接口

姿态保存在 `Entity` 的私有成员中。机体到 ENU 的旋转约定为 `Rz(yaw) * Ry(pitch) * Rx(roll)`。零姿态时机体轴与 ENU 轴重合。匀速步进保持姿态不变。

```cpp
#include "core/scene_loader.h"
#include "core/world.h"

int main() {
    auto scene = sim::SceneLoader::load("scenes/single_target.json");
    auto& entity = scene.entities.at(0);
    entity.set_attitude({0, 0, 0.5});
    entity.mount_sensor({1, "camera"});  // 默认禁用

    sim::World world(scene);
    world.set_entity_attitude(1, {0, 0, 1.0});
    auto angles = world.entity(1).attitude();
    auto mount = world.entity(1).sensor(1);
    world.reset();  // 偏航角恢复为初始值 0.5
}
```

`entity(id)` 返回副本。更新已注册实体的姿态时，使用 `World::set_entity_attitude()` 或线程安全的 `SimulationRunner::set_entity_attitude()`。用 `sensor_count()` 和 `sensors()` 获取传感器数量和挂载配置副本。

## 实时控制

在项目根目录执行 `.\build\sim_demo.exe`，默认以 1 倍速运行，约每秒打印一次两个实体的状态。点击 Windows 终端使其获得焦点后直接按键，无需回车。

| 按键 | 操作 |
|---|---|
| `P` | 暂停或继续 |
| `S` | 暂停后推进 1 步（场景中的 `dt` 秒） |
| `R` | 恢复初始状态并停在第 0 步，保留倍率 |
| `1` / `2` / `3` | 切换到 0.5 倍、1 倍、2 倍速 |
| `Q` | 停止并等待后台线程退出 |

## 实体管理

`World` 和 `SimulationRunner` 提供相同的实体接口。以下示例在同步模式下创建实体、推进一秒并移除实体。

```cpp
#include "core/world.h"

int main() {
    sim::World world({0.01, {}});
    const auto id = world.create_entity({7, "target", {0, 0, 100}, {10, 5, 0}});
    world.advance(100);
    const auto saved = world.snapshot();
    const auto target = world.entity(id);  // 位置为 (10, 5, 100) m
    world.remove_entity(id);               // saved 仍保留第 100 步的状态
}
```

- 调用方指定 ID。重复 ID 或非有限的位置、速度会触发 `std::invalid_argument`。删除后可重用 ID，新实体排在末尾。
- 用 `has_entity(id)` 和 `entity_count()` 查询是否存在及数量。查询不存在的实体会触发 `std::out_of_range`，删除不存在的实体返回 `false`。
- `clear_entities()` 只清空当前实体，保留时钟。`reset()` 恢复初始场景的实体、顺序和第 0 步状态。
- `EntityManager` 按插入顺序推进和生成快照。哈希索引使 ID 查询平均为 O(1)，删除时保持其余实体的顺序，耗时为 O(n)。
- 后台运行时通过 `SimulationRunner` 增删和查询实体。每次调用与物理步进互斥。要同时读取同一步的多个实体，请使用一次 `snapshot()`。

## C++ 事件调度

`World` 和 `SimulationRunner` 提供相同的事件接口。[EventManager](../engine/core/event_manager.h) 只读取仿真步数，不创建线程。实时模式仍由 `SimulationScheduler` 控制推进速度。

```cpp
#include "core/world.h"

int main() {
    sim::World world({0.01, {}});
    int samples = 0;
    auto id = world.schedule_periodic(5, [&](sim::World&, sim::EventId) {
        ++samples;
    }, sim::EventPriority::Sensor);
    world.advance(50);  // samples == 10
    world.cancel_event(id);
}
```

1. `schedule_once(delay, callback)` 与 `schedule_periodic(period, callback)` 使用相对当前步的正整数。首次到期分别在 `tick + delay`、`tick + period`。同一世界内 ID 唯一，重置后不复用。
2. 每步先更新运动，再执行到期回调。顺序为 `Channel → Sensor → Belief → Decision → Normal`，同优先级按最初注册顺序执行。默认优先级为 `Normal`。
3. 回调中可用传入的 `World&` 查询或修改实体、添加未来事件、取消自身或尚未执行的事件。请勿保留该引用。回调中递归推进、重置、结束记录或调用所属 runner 会抛出异常。
4. `pending_event_count()` 返回待执行任务数，包含雷达、发射机和接收机的周期任务。取消成功返回 `true`。`reset()` 清空原任务和量测缓存，按初始场景重建设备任务。Python 环境自行重新注册周期事件。回调抛错时当前推进立即停止，需重置后再推进。后台失败通过 `snapshot()` 或 `stop()` 报告，先调用 `stop()` 回收线程。

## 选择主动雷达模型

在雷达挂载的 `radar` 对象中加入 `"pulse_doppler": {}` 即可启用[信号级主动雷达](pulse_doppler.md)。它使用有限接收时间窗和实体的 `rcs_m2`（默认 1 平方米，0 表示无散射）。默认采用三阵元接收，设置 `pulse_doppler.array` 后启用可电子扫描的平面阵列。在 `World::advance_with_observations` 的 `ObservationOptions::beams` 中按平台和雷达 ID 给出本周期指向。省略 `pulse_doppler` 时使用下文的几何量测模型。

## 运行随机雷达示例

[随机场景](../scenes/radar_stochastic.json) 与[理想场景](../scenes/radar_geometry.json) 使用相同的平台和目标轨迹，便于比较。第一条运行命令输出第 1000 步时的最新帧，统计测试分别在单目标和无目标条件下各采样 10000 帧。

```powershell
.\build\sim_demo.exe --scene scenes/radar_stochastic.json --batch
.\build\radar_tests.exe statistics
```

在 `entities[].sensors[]` 的 `radar` 对象中配置以下参数。整个对象和各字段均可省略，默认保留 理想量测。

| 字段 | 默认值 | 示例值 | 含义 |
|---|---:|---:|---|
| `detection_probability` | 1 | 0.8 | 每帧对每个目标独立探测的概率，范围为 [0, 1] |
| `range_std_m` | 0 | 2 | 距离噪声标准差，米 |
| `azimuth_std_rad` | 0 | 0.01 | 方位角噪声标准差，弧度 |
| `elevation_std_rad` | 0 | 0.005 | 俯仰角噪声标准差，弧度 |
| `false_alarms_per_scan` | 0 | 1.5 | 每帧虚警数的泊松分布均值，允许 0 到 100000 |
| `false_alarm_max_range_m` | 1000 | 800 | 虚警距离上限，单位为米，须为正数。真实目标不受此上限影响 |
| `iq_receiver` | 关闭 | 见基带场景 | 非负信号功率 `signal_power` 和正噪声功率 `noise_power`。设 `carrier_hz > 0` 可启用[单程传播与天线方向图](observations.md#单程传播与天线方向图) |
| `mode_receiver` | 关闭 | 见类别场景 | 各模式对应的类别概率向量，等长且每行非负、和为 1 |
| `no_signal_class` | 不保留 | 0 | 用于表示接收机未收到信号的观测矩阵列号，必须在有效列范围内 |

- 漏检概率为 `1 - detection_probability`。仅给探测到的目标叠加三个独立的零均值高斯噪声。各标准差必须非负。带噪距离最小为 0，方位角折回到 [−π, π]，俯仰角限制在 [−π/2, π/2]。
- 虚警独立生成，距离均匀分布于 0 到配置上限，方向在球面上均匀分布。启用虚警后，回波与虚警打乱顺序，不提供真假标签。所有目标都漏检时仍可能有虚警。
- 场景 `seed`、平台 ID、传感器 ID 和采样步数共同确定随机序列。目标探测和噪声还使用目标 ID，虚警使用独立序列。同一构建下，固定输入可在重置、分段推进和关键帧恢复后复现后续扫描。跨标准库不保证随机结果逐位一致。
- 这些参数用于可控的算法实验。当前探测概率为常数，不随距离、功率或信道条件变化。

## 运行理想雷达示例

在项目根目录用 PowerShell 运行 [雷达场景](../scenes/radar_geometry.json)。

```powershell
.\build\sim_demo.exe --scene scenes/radar_geometry.json --batch
ctest --test-dir build -R "radar" --output-on-failure
```

固定平台位于 `(0, 0, -2)` 米，雷达向上偏移 2 米，天线位于 ENU 原点。每 5 步采样一次。下表列出第 1000 步（10 秒）的预期量测。

| 目标位置（仅供验证） | 距离（米） | 方位角（弧度） | 俯仰角（弧度） |
|---|---:|---:|---:|
| `(200, 0, 0)` | 200 | 0 | 0 |
| `(0, 300, 300)` | 424.264 | 1.5708 | 0.785398 |

### 采样与坐标约定

- 将实体挂载项设为 `"type": "radar", "enabled": true` 即可启用。更新周期 `update_period_s` 必须是场景 `dt` 的正整数倍。采样在回合第 0 步之后的周期整数倍执行，动态添加平台和从关键帧恢复时沿用相同时间点。
- [SensorSystem](../engine/sensors/sensor_system.cpp) 在运动和信道事件之后、信念更新之前调用 [RadarSensor](../engine/sensors/radar_sensor.cpp)。几何量测模型对宿主平台以外的所有实体进行探测判断，不限制距离或视场。
- 安装偏移使用机体坐标，安装姿态相对机体。先用平台姿态旋转偏移得到天线位置，再把指向目标的向量旋转到雷达坐标系。方位角从局部 +X 朝 +Y 为正，俯仰角从局部 XY 平面向 +Z 为正。正上方或正下方的方位角取 0，零距离时两个角都取 0。

`World::latest_sensor_scans()` 和 `SimulationRunner::latest_sensor_scans()` 返回各雷达最近一次扫描的副本。每帧包含时间、平台和传感器编号、天线位置、局部到 ENU 的旋转矩阵及量测列表。每条量测提供 `range_m`、`azimuth_rad`、`elevation_rad` 和可选的 `signal_class` 或 `iq`，不提供目标 ID、真实模式和目标世界坐标。首次采样前没有帧。已采样且既无探测回波又无虚警时，返回带时间戳的空帧。

C++ 的普通 `advance()` 和实时模式只保留每台雷达最近一次实际扫描。同步实验中用 `advance_with_observations()` 返回独立的 `ObservationBuffer`，其 `frames` 按时间和传感器注册顺序排列。跳过采样不改写上次实际扫描的时间戳。

```cpp
#include "core/scene_loader.h"
#include "core/world.h"

int main() {
    sim::World world(sim::SceneLoader::load("scenes/radar_geometry.json"));
    auto first = world.advance_with_observations(50);   // 10 帧，均已采样
    auto idle = world.advance_with_observations(50, {.sample = false});  // 10 帧，均跳过
    auto evaluation = world.advance_with_observations(50, {.capture_truth = true});
    // evaluation.frames[i] 与 evaluation.truth[i] 对应同一台雷达的同一采样时点
}
```

## 批量运行和验收

```powershell
.\build\sim_demo.exe --batch
.\build\event_tests.exe multirate
ctest --test-dir build -j 2 --output-on-failure
```

启用 Python 构建时，`ctest --test-dir build -V -R python` 会比较 C++ 与 Python 中两个实体从第 0 步到第 1000 步的位置、速度和姿态，同时验证并行环境隔离、多雷达顺序、采样动作、评价标签及回合边界。

示例每步推进 0.01 秒，1000 步后时间为 10 秒。`target` 和 `target2` 的位置应分别为 `(100, 50, 100) m` 和 `(20, -12, 53) m`，速度保持不变。执行 `.\build\world_tests.exe motion` 可查看单实体测试的最大分量误差，验收要求小于 `1e-8 m`。

实时测试分别以 1 倍速运行 10 秒、2 倍速运行 5 秒，检查仿真时间与实际经过时间乘以倍率的差值是否小于 50 毫秒。用 `ctest --test-dir build -V -R "runner\.(realtime|double_speed)"` 查看测量结果。高负载或调试断点可能使测试超时。
