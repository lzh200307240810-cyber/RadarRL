# Python 环境与信念估计

在仓库根目录按[构建说明](../README.md)配置 Python 和 `PYTHONPATH`。

## 快速运行算法示例

```powershell
python python/multirate_demo.py
```

[示例](../python/multirate_demo.py) 使用 `radar_stochastic.json`，依次执行采样、跳过、恢复采样。每次决策推进 50 个物理步，步长 0.01 秒。两次调用之间仿真时间保持不变。

| 动作 | 帧所在步数 | 返回帧数 | 实际采样次数 | 信念更新时点 |
|---|---|---:|---:|---:|
| `1` 采样 | 5、10、…、50 | 10 | 10 | 10 |
| `0` 跳过 | 55、60、…、100 | 10 | 0 | 10 |
| `1` 恢复 | 105、110、…、150 | 10 | 10 | 10 |

### Python 环境

```python
from env.simulation_env import SimulationEnv

env = SimulationEnv("scenes/radar_stochastic.json", max_ticks=1000)
try:
    obs, config = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(1)
    for frame in obs["frames"]:
        print(frame.tick, frame.platform_id, frame.sensor_id, frame.sampled)
        for m in frame.measurements:
            print(m.range_m, m.azimuth_rad, m.elevation_rad)
finally:
    env.close()
```

`obs` 含 `tick`、`time` 和只读元组 `frames`。每个 `ObservationFrame` 含 `episode_id`、`tick`、`time`、`platform_id`、`sensor_id`、`sampled` 及 `measurements`。已采样帧还提供本机天线的 `origin_m` 和 `sensor_to_enu`，停采时两者为 `None`。回合编号从 0 开始。帧覆盖区间为 `(start_tick, tick]`，不重复上次推进的末帧。`reset()` 返回的帧元组为空。

| 状态 | `sampled` | `measurements` |
|---|---|---|
| 到期但动作要求跳过 | `False` | 空，不计算噪声或虚警 |
| 执行扫描但没有回波 | `True` | 空，可能无目标或全部漏检 |
| 执行扫描且收到回波 | `True` | 一条或多条量测，可能含虚警 |

- 默认动作作用于当前决策周期内所有启用的雷达。传入 `action_table` 可[按设备调度采样](#按设备调度采样)。每台设备按挂载的 `update_period_s` 独立调度，切换动作保持原有采样时点。未启用或区间内未到期的雷达不产生帧。`multi_target.json` 中的雷达默认禁用。
- `decision_ticks` 和 `channel_ticks` 默认分别为 50 和 2。保留的 M3 参数 `sensor_ticks` 默认 5，现仅控制 `belief` 更新时点。事件列表中的 `sensor` 对应实际扫描，多个雷达同时采样会产生多条事件。
- `info["observations"]` 与 `obs["frames"]` 指向同一个元组。`info` 另含 `action`、`episode_id`、`start_tick`、`tick`、`ticks`、`time` 和按执行顺序排列的 `events`。
- `reward` 固定为 `0.0`，`terminated` 为 `False`。设置 `max_ticks` 时，末次推进会缩短到上限并返回 `truncated=True`，下一回合需先 `reset()`。
- 每个环境独占一个世界。不同实例的 `advance()` 可在不同 Python 线程上并行，C++ 计算期间释放 GIL。每个环境的决策由一个调用方按顺序提交。固定场景的匀速运动暂不消耗随机数。启用 SQLite 记录时，同一文件的各回合必须使用相同种子。

### 主动雷达回波

使用[脉冲多普勒场景](../scenes/pulse_doppler.json)时，`obs["frames"]` 的量测另含 `radial_velocity_mps`、`measured_doppler_hz` 和 `snr_db`。启用 `retain_iq` 后可通过 `frame.radar_burst.iq` 获取各阵元接收样本。几何模型中这些可选量测和 `radar_burst` 为 `None`。详见[测角原理与跟踪器配置](pulse_doppler.md)。

### 独立接收帧

使用[独立收发设备场景](../scenes/independent_devices.json)且未指定动作表时，`env.step(0)` 会跳过雷达扫描，独立接收机继续按各自的周期采样。下面的 10 步中，接收机 1 产生 5 帧，接收机 2 产生 3 帧。

```python
from env.simulation_env import SimulationEnv

env = SimulationEnv("scenes/independent_devices.json", decision_ticks=10)
try:
    env.reset(seed=42)
    obs, _, _, _, info = env.step(0)
    for frame in info["receiver_frames"]:
        print(frame.tick, frame.platform_id, frame.receiver_id, frame.iq.shape)
finally:
    env.close()
```

`World.advance()` 同样返回 `receiver_frames`。每帧提供回合、步数、时间、接收平台、接收机 ID、接收端的 `channel_id`、采样率和只读 `complex64` 数组。每个采样时点只输出一个 256 点信号块。接收机先叠加同通道外部发射机的复包络，再加入一次噪声。没有有效发射时仍返回噪声。当前模型不做射频滤波或自动调谐。

发射源 ID、工作模式和传播参数不会进入接收帧。事件列表中的 `receiver` 表示接收机采样。原有 `obs["frames"]`、信念估计器和 Python 实验日志仍处理雷达量测。实体级 `mode_changes()` 不包含各发射机的独立时间表。

### 按设备调度采样

运行 `python python/belief_manager_demo.py --scheduled` 可按编号执行[示例动作表](../python/experiments/independent_devices.py)。每个动作持续一个决策周期。

| 动作 | 采样设备 | 动作 | 采样设备 |
|---|---|---|---|
| 0 | 全部停采 | 4 | RX1、RX2 |
| 1 | 雷达 | 5 | 雷达、RX1 |
| 2 | RX1 | 6 | 雷达、RX2 |
| 3 | RX2 | 7 | 雷达、RX1、RX2 |

```python
from env.simulation_env import SimulationEnv
from experiments.independent_devices import DEVICE_ACTIONS, SCENE

env = SimulationEnv(SCENE, decision_ticks=10, action_table=DEVICE_ACTIONS)
try:
    env.reset(seed=42)
    obs, _, _, _, info = env.step(5)
    counts = info["sample_counts"]
    print(counts["radars"][1, 1])     # 2 次扫描
    print(counts["receivers"][1, 1])  # 5 个 I/Q 块
    print(counts["receivers"][1, 2])  # 0 个 I/Q 块
finally:
    env.close()
```

自定义动作表可传入一组 `sim_engine.DeviceSchedule`，动作编号为其下标。也可直接调用 `world.advance(10, schedule=DeviceSchedule(radars=[(1, 1)], receivers=[(1, 2)]))`。两类设备分别按 `(平台 ID, 设备 ID)` 选择，列表留空表示该类全部停采。设备需在场景中启用。显式计划与 `sample_sensors=False` 互斥。

启用动作表后，`info["schedule"]` 保存本次计划，`info["sample_counts"]` 按实际执行次数统计。一次雷达扫描无论有多少回波都计一次。停采雷达保留 `sampled=False` 的到期帧，停采接收机不合成 I/Q，也不产生接收帧。其他接收机仍可更新同一个信号区域。当前尚未按次数扣减预算或计算奖励。

### 真值与评估

`env.snapshot()` 返回当前步的实体真值副本。需要逐帧评价时，创建环境时指定 `capture_truth=True`，在下一次推进或重置前调用 `env.truth_frames()`。默认关闭时返回空元组。评价数据不进入 `obs` 或 `info`。

```python
from env.simulation_env import SimulationEnv

env = SimulationEnv("scenes/radar_stochastic.json", capture_truth=True)
try:
    env.reset(seed=42)
    obs, *_ = env.step(1)
    for frame, truth in zip(obs["frames"], env.truth_frames(), strict=True):
        for m, source in zip(frame.measurements, truth.source_ids, strict=True):
            print(frame.tick, m.range_m, source)  # 真实回波对应实体 ID，虚警为 None
finally:
    env.close()
```

每个 `TruthFrame` 通过 `entities` 提供该时点的实体状态。跳过采样时仍可读取相应状态，`source_ids` 为空。开启评价会复制逐帧实体数据，训练时可保持关闭。脉冲多普勒模型的接收样本叠加了多个来源，`source_ids_available=False`，逐峰来源为 `None`，不能据此标记为虚警。

### Python 底层接口

直接使用 `sim_engine.World` 时，`advance(ticks, sample_sensors=True)` 返回该段步数、时间、事件和 `observations`。传入 `sample_sensors=False` 只跳过本次推进中的雷达采样。构造函数同样支持 `capture_truth=True`。

```python
from sim_engine import EventPriority, World

world = World("scenes/multi_target.json")
handle = world.schedule_periodic(5, "sample", EventPriority.SENSOR)
world.schedule_once(10, "evaluate", EventPriority.DECISION)
batch = world.advance(10)  # 第 5 步 sample，第 10 步 sample、evaluate
world.cancel_event(handle)
world.reset(seed=42)
```

`measurement.iq` 返回只读 NumPy 视图。视图持有整帧，推进或重置环境后仍然有效。需要修改数据，或只想长期保留一条量测时，用 `measurement.iq.copy()`。

## 双分支信念管理

运行 `python python/belief_manager_demo.py`。示例用[外部先验和标定](../python/experiments/independent_devices.py)初始化一条航迹和两台接收机。每个环境配置一个 [BeliefManager](../python/belief/belief_manager.py)，每次重置环境时同步重置信念。

```python
from env.simulation_env import SimulationEnv
from experiments.independent_devices import SCENE, make_belief_manager

env = SimulationEnv(SCENE, decision_ticks=10)
manager = make_belief_manager()
try:
    _, config = env.reset(seed=42)
    state = manager.reset(config["dt"])
    for action in (0, 1):
        obs, _, _, _, info = env.step(action)
        state = manager.update(obs, action, receiver_frames=info["receiver_frames"],
                               episode_id=info["episode_id"])
        print(state.tick, state.tracks[0].mean, state.signals[0].mode_probabilities)
finally:
    env.close()
```

| 状态 | 输入与更新 | 默认融合特征 |
|---|---|---|
| `state.tracks` | UKF/JPDA 按航迹处理雷达量测，停采或无覆盖时只预测，有覆盖时按探测概率处理漏检 | 每条 14 维，位置、速度、协方差对角线、存在概率、距上次覆盖的秒数 |
| `state.signals` | 每个全局信号区域汇总多台接收机的观测，模式按物理步预测 | 每个区域 12 维，五种模式概率、熵、模式证据年龄、ENU 单位方向三分量、测角标准差、测角年龄 |

两路分别按帧时间更新，再预测到决策时刻。没有接收帧时只做预测，收到纯噪声块时仍计算证据。同一设备同一时刻只能提交一帧。两路和融合都成功后，`manager.get_belief()` 才返回新状态。

运动分支直接维护 `MotionBelief`，不构造模式先验或逐帧诊断记录。需要查看每帧的关联概率或随量测附带的模式证据时，使用联合估计器 `UkfJpdaEstimator.reset(dt)` 和 `update(obs)`，从返回值的 `frames` 读取。区域匹配由 `SignalPerception.fuse(observations)` 统一完成，以便在多个区域同时命中时排除歧义。

默认 `state.representation` 按航迹先验和区域配置顺序拼接，维数为 `14 × 航迹数 + 12 × 区域数`。本例从 28 维变为 38 维。原来使用 `state.receivers` 的代码应改用 `state.signals` 和 `signal_id`。年龄单位为秒，未知时为 `-1`，缺失方向及标准差填零。切换接收机不会改变向量长度。

### 主动阵列与八方向被动接收

运行 `python python/array_station_demo.py`。每个决策周期为 5 步，即 50 ms。[动作表](../python/experiments/array_station.py)中的一次主动扫描占用一部雷达，产生 16 路阵元数据。每台被动接收机单独计数。

| 动作 | 本周期请求采样的设备 |
|---|---|
| 0、1、2、3 | 依次为全停、仅主动、八台被动、主动加八台被动 |
| 4 至 11 | 单独开启 RX1 至 RX8 中的一台 |
| 12 至 19 | 依次开启 RX1 与 RX2、RX2 与 RX3，直到 RX8 与 RX1 |

动作选择设备，`beams` 单独指定各主动阵列的本地方位和俯仰，单位为弧度。以下示例同时开启八路被动接收。

```python
from math import radians
from env.simulation_env import SimulationEnv
from experiments.array_station import DEVICE_ACTIONS, RADAR, SCENE

env = SimulationEnv(SCENE, decision_ticks=5, action_table=DEVICE_ACTIONS)
env.reset(seed=42)
obs, _, _, _, info = env.step(3, beams={RADAR: (radians(12), radians(6))})
frame, = obs["frames"]
print(frame.beam.azimuth_rad, frame.beam.elevation_rad, len(frame.measurements))
env.close()
```

`RADAR` 是 `(平台 ID, 雷达 ID)`。原生接口 `world.advance(5, schedule=DEVICE_ACTIONS[3], beams=...)` 使用同一格式。本周期的所有扫描共用一个指向，下次省略即回到本地正前方。每副面板一次形成一个波束。命令若指向未启用、未选中或非平面阵列的设备，或超出[扫描锥](pulse_doppler.md#单副平面阵列)，引擎会在推进时间前拒绝。

`frame.beam` 记录本次实际使用的指令、权重和距离窗。即使没有检出或关闭 I/Q 保存，这些参数也可用。跳过采样和非平面阵列帧的该字段为 `None`。复现实验时需按周期重新提供设备动作和指向。

[比幅测向](../python/perception/sectors.py)只读取接收 I/Q、本机指向 `boresight_enu`、峰值增益和接收机标定。同一时刻对各路功率去噪、校正增益，再利用余弦平方方向图拟合水平方向。至少需要两个信号足够强且指向不共线的通道。结果为 ENU 方位，`elevation_rad=None`。特征中的水平向量不代表测到了零俯仰。主动量测则在雷达本地坐标系中。

示例假设各接收机水平、近似共址、同频段有一个主导辐射源。每个时刻只取信噪比最高的一路模式证据，八个方向共享一个 `SignalBelief`。部分接收机静默时可能只是指向不合适，全环静默才用噪声证据更新模式。无有效新方位时保留旧值和时间戳。示例中的 `-` 表示当步没有新量测。

### 多接收机测角融合

1. C++ 接收机提供 I/Q 和本机调谐信息。当前单路 I/Q 模型没有原生测角输出。下面用外部 AoA 样本演示，角度统一为 ENU 弧度，方位从东向北为正。
2. [SignalPerception](../python/perception/signals.py) 负责设备标定、区域关联和同一时刻的观测融合。接收机编号用于标定和去重。每个 `SignalRegion` 由实验指定名称和通道，可选方向中心与半锥角。无方向区域只接收无 AoA 的证据，有方向区域要求实测 AoA。没有匹配或匹配多个区域的观测不更新信念。
3. `BeliefManager` 只向信号估计器传递每个时刻、每个区域的一份融合证据。仅有测角时更新方向及 `last_aoa_tick`，模式只随时间预测。仅有模式证据时更新 `last_mode_tick`，保留上次测角及其时间。

```python
from math import pi, radians
from experiments.independent_devices import make_belief_manager
from perception.signals import AoA, SignalObservation, SignalPerception, SignalRegion

regions = [
    SignalRegion("east", 7, (0., 0.), radians(20)),
    SignalRegion("west", 7, (pi, 0.), radians(20)),
]
manager = make_belief_manager(perception=SignalPerception(regions))
manager.reset(.01)
reports = [
    SignalObservation(episode_id=0, tick=5, time=.05, platform_id=1,
                      receiver_id=rx, channel_id=7,
                      aoa=AoA(radians(az), 0., radians(2)))
    for rx, az in enumerate([-2, 2, -1, 1, 179, -179, 178, -178], start=1)
]
state = manager.update({"tick": 5, "time": .05, "frames": ()}, 0,
                       signal_observations=reports)
for signal in state.signals:
    print(signal.signal_id, signal.aoa.direction, signal.last_mode_tick)
```

此例假设接收机近似共址，同一区域有一个主导信号，各测量误差条件独立。方向按角度方差的倒数加权，在单位向量上融合。保留最近一次融合方向，暂不外推角速度。独立的模式对数似然比相加后只应用一次先验。若同一块同时有 I/Q 和测角，用 `perception.observe(frame, aoa=angle)` 构造联合观测，只提交到 `signal_observations`。同一平台、同一设备、同一时刻重复提交会报错。

区域表示可观测范围，不能直接确定发射源身份。默认场景的两个无方向区域分别对应通道 7 和 8。当前不做同一区域内多源分离、跨站定位或信号与运动航迹的自动绑定。

### 接入学习模型

[接口定义](../python/belief/interfaces.py)不依赖训练框架。保持环境和 C++ 引擎不变，可分别替换以下组件。

- **单帧识别**。从 `perception.signals` 导入 `IqEvidence`。给 `SignalPerception(regions, receivers)` 的设备标定字典传入实现 `log_ratios(iq, sample_rate_hz)` 的对象。按 Standby、VS、RWS、TWS、STT 顺序输出相对噪声的五个对数似然比。
- **分支估计**。将 `MotionEstimator` 或 `SignalEstimator` 实例传给 `BeliefManager(motion, signal, fusion, perception=perception)`。运动分支通过 `reset(dt)` 初始化，输入雷达帧。信号分支通过 `reset(dt, signal_ids)` 初始化，输入融合后的 `SignalEvidence`。
- **融合映射**。使用 `make_belief_manager(fusion=model)`。模型签名为 `model(previous, tracks, signals, context)`，返回值保存在 `state.representation`，下次作为 `previous` 传入。重置时 `previous` 和 `context.action` 均为 `None`。决策时可使用动作和经过的秒数 `context.delta_t`。模型应返回新状态，避免原地修改上一周期的数据。

## 非神经网络信念估计

[示例配置](../python/experiments/emitter_tracking.py) 定义先验、接收机标定和动作序列。保存实验时请使用新文件名。

```powershell
python python/belief_demo.py --record recordings/run_belief_01.sqlite --capture-truth
```

### 从 I/Q 样本推断工作模式

默认运行[复基带场景](../scenes/emitter_iq.json)，共 500 步，每步 0.01 秒。加 `--categorical` 可运行[原混淆矩阵场景](../scenes/emitter_tracking.json)作对照。两者使用相同的运动、采样和模式时间表。第 101 至 150 步停采，辐射源 2 的第一次切换发生在停采期间。

| 辐射源 2 起始步 | 状态名 | 含义 | 本实验中的合成波形 |
|---:|---|---|---|
| 0 | `standby` | 待机 | 只有接收机噪声，仍可能有主动雷达几何回波 |
| 125 | `vs` | 速度搜索 | 均匀间隔的短脉冲 |
| 205 | `rws` | 边搜索边测距 | 交替间隔的脉冲序列 |
| 300 | `tws` | 边扫描边跟踪 | 与 RWS 共用前六个脉冲，最后两个脉冲的时刻不同 |
| 400 | `stt` | 单目标跟踪 | 两组紧凑脉冲 |

1. [C++ 基带生成器](../engine/channel/baseband.cpp) 对每条量测生成 256 个复数采样点，采样率 25.6 kHz，每块 10 ms。四种发射波形平均功率相同。默认每块独立抽取循环时移与复高斯衰落增益，再叠加复高斯白噪声。虚警和没有辐射源的实体也有等长的纯噪声块。I/Q 路径不生成分类标签。
2. [Python 接收机](../python/perception/baseband.py) 用 FFT 计算样本与四个参考波形在所有循环时移上的相关性。对未知增益和时移求平均，得到相对纯噪声的五维对数似然比 `iq_log_ratios`。待机是参考项，其值为 0。`iq_probabilities[j]` 是在均匀模式先验下仅用第 j 条量测推断的概率。
3. [信念估计器](../python/perception/belief.py) 将对数似然与 HMM 预测分布结合，供 JPDA 联合关联及航迹更新。每步先验为保持状态 99.8%，转到其他每个状态各 0.05%。`track.mode_probabilities` 包含历史信息与关联不确定性。只在评价时读取真实模式。

**模型范围**　这个雷达示例使用已知模板，按量测隔离信号块。每块以扫描时的模式生成，未模拟连续射频传播或真实设备波形。虚警和待机的信号模型相同，单凭 I/Q 不能区分两者。独立收发设备及同通道叠加见[独立接收帧](#独立接收帧)。

默认场景的 `signal_power=0.1`、`noise_power=1.0` 对应发射状态下平均每个复采样点的信噪比 −10 dB。可分别修改场景中的仿真功率和 `make_estimator()` 中 `IqLikelihood` 的标定功率，研究模型失配。将仿真信号功率设为 0 可以检查纯噪声对照组。

### 基带信号链

[RadarSensor](../engine/sensors/radar_sensor.cpp) 仍按雷达扫描周期为已检出的目标和虚警生成 I/Q。目标漏检时没有对应的信号块。场景和 SQLite 回放继续使用原有的 `radar.iq_receiver` 字段。

[挂载配置](../engine/sensors/sensor_mount.h)中的 `IqConfig` 将场景字段映射到发射机和接收机。随量测采样和独立接收机共用 [link_envelope](../engine/channel/baseband.cpp)。调用顺序为 `Transmitter::emit` → `link_envelope` → `Receiver::sample`。多源接收时先叠加各链路的包络，接收机只加一次噪声。

| 模块 | 输入和输出 |
|---|---|
| [发射机](../engine/devices/transmitter.cpp) 和[波形](../engine/signals/waveform.cpp) | 根据模式选取单位功率模板，携带发射功率和载频。待机或无辐射源时输出零信号。 |
| [天线](../engine/devices/antenna.cpp) | 根据本地轴向和视线方向计算线性功率增益，收发两端各自计算。 |
| [信道](../engine/channel/propagation.cpp) | 应用传播损耗、时延、相位、多普勒和衰落，输出未加接收噪声的双精度包络。 |
| [接收机](../engine/devices/receiver.cpp) | 仅从包络和噪声随机流生成 `complex64` 数据。真实模式、实体身份和路径参数留在仿真侧。 |

固定块长度和采样率定义在 [IqFormat](../engine/signals/iq_block.h)。需要验证模块边界和随机序列时，在仓库根目录运行 `ctest --test-dir build -R "baseband|python.iq|recording.iq" --output-on-failure`。

### 单程传播与天线方向图

在场景的 `radar.iq_receiver` 中指定正数 `carrier_hz`，即可启用外部辐射源到接收天线的[自由空间信道](../engine/channel/propagation.cpp)。省略载频或设为 0 时保留原实验。以下示例用相同的功率单位设置发射功率和接收机噪声功率。

```json
{
    "carrier_hz": 300000000,
    "signal_power": 1.0,
    "noise_power": 0.000001,
    "tx_peak_gain_dbi": 1.76,
    "rx_peak_gain_dbi": 1.76
}
```

- 收发两端默认使用水平全向短偶极子，水平面 360° 等增益。相对局部水平面的仰角为 θ 时，功率增益为峰值乘 cos²θ，默认峰值约 1.76 dBi。发射端随实体姿态转动，接收端采用平台与挂载的组合姿态。示例中的峰值设置对该接收机的全部链路生效。
- 距离 R 取自发射实体与接收天线的真实位置。远场功率按 Friis 公式乘以 Gt Gr (λ / 4πR)²，接收机噪声在传播后叠加。极近距离将自由空间损耗下限设为 0 dB，位置重合时使用单位传输、零时延和零频移。
- 时延 R/c 同时作用于载波相位和周期包络。包络通过频域相移实现分数采样点延迟，周期为 10 ms。每块沿用采样时的工作模式，未缓存跨模式切换的发射历史。
- 块内按径向速度计算单程多普勒，接近时频移为正，远离时为负。频移绝对值达到 12.8 kHz 时拒绝生成混叠信号。相同种子下，每条链路固定衰落增益和初始循环时移，用每次扫描的距离确定载波初相，噪声逐次更新。

该信道只改变 I/Q 样本。主动雷达的检出概率和几何量测仍由传感器配置控制。Python 接收机看不到真实频移或增益，现有模板未做多普勒补偿。比较估计结果时，按接收端功率和噪声重新标定 `IqLikelihood`。

### 真值、观测和估计的边界

1. **仿真真值**由实体的 `emitter_modes` 给定。第一项从第 0 步开始，后续步数严格递增，新模式从指定步生效。开启 `capture_truth=True` 后，`env.mode_changes()` 返回本次推进中的切换，包含两次扫描之间的切换。首次非空推进还返回初始模式。`env.truth_frames()` 提供每帧的 `emitter_modes` 和回波来源。两者都只保留最近一次推进的数据。
2. **传感器观测**随雷达量测返回。`radar.iq_receiver` 和 `radar.mode_receiver` 互斥。仅后者使用混淆矩阵和可选的无信号列 `no_signal_class`。未指定保留列时，类别 0 仍是普通标签。
3. **信念估计**只接收 `obs`。先验航迹、雷达标定、模式观测概率和每步转移矩阵由实验端提供。航迹编号独立于实体 ID。估计器不读取场景文件、真值、未来切换时刻或日志。

| 情况 | 帧或量测字段 | 估计器处理 |
|---|---|---|
| 停采 | `frame.sampled=False` | 只预测 |
| 已采样但没有回波 | `frame.sampled=True`，量测列表为空 | 更新存在概率，不提供模式证据 |
| 有回波，未配置模式接收机 | `m.signal_sampled=False` | 只使用几何信息 |
| 有 I/Q 样本 | `m.iq` 为只读 `complex64` 数组，`m.signal_class=None` | 从波形推断模式，待机也会采样噪声 |
| 类别接收机未收到信号 | `m.signal_sampled=True`，`m.iq` 和 `m.signal_class` 都为 `None` | 按无信号列和关联概率更新 |
| 有回波及类别观测 | `m.signal_sampled=True`，`m.signal_class` 为整数 | 按对应列和关联概率更新 |

```python
from experiments.emitter_tracking import SCENE, make_estimator
from env.simulation_env import SimulationEnv

env = SimulationEnv(SCENE)
try:
    tracker = make_estimator()
    _, config = env.reset(seed=42)
    tracker.reset(config["dt"])
    obs, *_ = env.step(1)
    result = tracker.update(obs)
    for frame, estimate in zip(obs["frames"], result.frames, strict=True):
        for j, m in enumerate(frame.measurements):
            print(frame.tick, j, m.iq.shape, estimate.iq_probabilities[j])
    for track in result.tracks:
        print(track.track_id, track.mean, track.existence_prob,
              dict(zip(tracker.mode_names, track.mode_probabilities)))
finally:
    env.close()
```

[估计器](../python/perception/belief.py) 按帧顺序处理整个决策周期。`result.frames` 是各帧处理后的信念，`result.tracks` 已预测到决策末步。每次环境重置时也要重置估计器。

- [UKF](../python/perception/ukf.py) 使用匀速预测和非线性极坐标量测更新，输出 ENU 位置、速度和 6×6 协方差。
- [JPDA](../python/perception/jpda.py) 在门限内计算一对一联合关联概率，考虑漏检、虚警和航迹竞争。适用于少量已初始化航迹，暂不自动起始或删除航迹。动态规划表超过 `2^21` 个元素会报错。
- 隐马尔可夫模型按经过的物理步数预测模式分布，再结合观测证据和关联概率更新。停采只预测。已采样但无回波时会更新存在概率，不产生模式证据。

### 实验记录

[ExperimentLog](../python/evaluation/experiment_log.py) 每个决策周期提交一次 SQLite 事务。单独使用 `--record` 时真值表为空。加入 `--capture-truth` 后可离线评估。实验文件与[C++ 回放文件](recording.md)分开，`--verify` 只用于 C++ 回放文件。

| 数据 | 表和字段 | 说明 |
|---|---|---|
| 运行参数 | `metadata`、`decisions` | 种子、步长、模式顺序、转移矩阵、接收机标定、动作和决策区间 |
| 真实模式 | `mode_changes`、`entity_truth.emitter_mode` | 按实体记录初始模式、切换步数和逐帧状态 |
| 观测 | `frames.sampled`、`measurements.signal_sampled`、`measurements.signal_class` | 分别记录雷达采样、模式接收机采样和可选类别，I/Q 路径中类别为 SQL NULL |
| 信号 | `iq_blocks` | 按 `(frame_id, ordinal)` 对齐量测。用 `np.frombuffer(samples_c64le, dtype="<c8")` 读取复样本，`sample_rate_hz` 给出采样率。另存对数似然比和单块模式概率 |
| 评价标签 | `return_truth.source_id` | 用 `(frame_id, ordinal)` 对齐回波，虚警来源为 SQL NULL |
| 后验分布 | `beliefs` | 每条航迹的均值、协方差、存在概率、`mode_probs` 和 `association_probs`。关联向量依次为未匹配、回波 0、回波 1 等，停采为 NULL。`frame_id IS NULL` 标记决策末步记录 |

查询停采前后航迹 A 的模式概率，可按帧时间与单独的真值记录比较。

```sql
SELECT d.episode_id, f.tick, f.sampled, b.mode_probs
FROM beliefs AS b JOIN frames AS f ON b.frame_id = f.id
JOIN decisions AS d ON f.decision_id = d.id
WHERE b.track_id = 'A' AND f.tick BETWEEN 100 AND 200
ORDER BY d.episode_id, f.tick, f.id;
```
