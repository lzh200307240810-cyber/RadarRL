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

- 动作作用于当前决策周期内所有启用的雷达。雷达按挂载的 `update_period_s` 独立调度，切换动作保持原有采样时点。未启用或区间内未到期的雷达不产生帧。`multi_target.json` 中的雷达默认禁用。
- `decision_ticks` 和 `channel_ticks` 默认分别为 50 和 2。保留的 M3 参数 `sensor_ticks` 默认 5，现仅控制 `belief` 更新时点。事件列表中的 `sensor` 对应实际扫描，多个雷达同时采样会产生多条事件。
- `info["observations"]` 与 `obs["frames"]` 指向同一个元组。`info` 另含 `action`、`episode_id`、`start_tick`、`tick`、`ticks`、`time` 和按执行顺序排列的 `events`。
- `reward` 固定为 `0.0`，`terminated` 为 `False`。设置 `max_ticks` 时，末次推进会缩短到上限并返回 `truncated=True`，下一回合需先 `reset()`。
- 每个环境独占一个世界。不同实例的 `advance()` 可在不同 Python 线程上并行，C++ 计算期间释放 GIL。每个环境的决策由一个调用方按顺序提交。固定场景的匀速运动暂不消耗随机数。启用 SQLite 记录时，同一文件的各回合必须使用相同种子。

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

每个 `TruthFrame` 通过 `entities` 提供该时点的实体状态。跳过采样时仍可读取相应状态，`source_ids` 为空。开启评价会复制逐帧实体数据，训练时可保持关闭。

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

1. [C++ 基带生成器](../engine/channel/baseband.cpp) 对每条量测生成 256 个复数采样点，采样率 25.6 kHz，每块 10 ms。四种发射波形平均功率相同。每块独立抽取循环时移与复高斯衰落增益，再叠加复高斯白噪声。虚警和没有辐射源的实体也有等长的纯噪声块。I/Q 路径不生成分类标签。
2. [Python 接收机](../python/perception/baseband.py) 用 FFT 计算样本与四个参考波形在所有循环时移上的相关性。对未知增益和时移求平均，得到相对纯噪声的五维对数似然比 `iq_log_ratios`。待机是参考项，其值为 0。`iq_probabilities[j]` 是在均匀模式先验下仅用第 j 条量测推断的概率。
3. [信念估计器](../python/perception/belief.py) 将对数似然与 HMM 预测分布结合，供 JPDA 联合关联及航迹更新。每步先验为保持状态 99.8%，转到其他每个状态各 0.05%。`track.mode_probabilities` 包含历史信息与关联不确定性。只在评价时读取真实模式。

**模型范围**　这是合成基带实验，采用已知模板和按量测隔离的信号块。每块以扫描时的模式生成，未模拟连续射频传播、多个信号源混叠、独立被动接收机调度或真实设备波形。虚警和待机的信号模型相同，单凭 I/Q 不能区分两者。

默认场景的 `signal_power=0.1`、`noise_power=1.0` 对应发射状态下平均每个复采样点的信噪比 −10 dB。可分别修改场景中的仿真功率和 `make_estimator()` 中 `IqLikelihood` 的标定功率，研究模型失配。将仿真信号功率设为 0 可以检查纯噪声对照组。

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
