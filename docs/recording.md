# C++ 记录与回放

## SQLite 仿真记录

记录默认关闭。在项目根目录用 `--record` 开启，控制台会打印实际文件路径。省略文件名时，在当前工作目录的 `recordings/` 下自动创建独立文件。指定的文件若已存在，程序会报错退出，保留原文件。

```powershell
# 实时运行，按 Q 正常结束并等待写盘
.\build\sim_demo.exe --record

# 同步运行 1000 步，每 5 步记录一次
.\build\sim_demo.exe --batch --record recordings/run01.sqlite --sample-every 5

# 从初始场景重算全部回合并校验
.\build\sim_demo.exe --verify recordings/run01.sqlite
```

在 VS Code 中也可以把 [multi_target.json](../scenes/multi_target.json) 顶层的 `recording.enabled` 改为 `true`。命令行的 `--record`、`--no-record` 和 `--sample-every N` 优先于场景配置。

```json
{
    "recording": {
        "enabled": false,
        "sample_every_ticks": 5,
        "checkpoint_every_ticks": 100,
        "queue_capacity": 256
    }
}
```

采样间隔和队列容量均为正整数。间隔按物理步数计算，默认场景每 0.05 仿真秒采一次，改变运行倍率不会改变采样点。第 0 步和各回合末步都会记录。同一步只留一帧，结束时以最终状态为准。`reset()` 结束当前回合并递增 `episode_id`，从 0 开始编号。

独立写入线程批量提交事务。队列满时仿真线程等待空位，磁盘持续过慢可能影响实时性。用 `Q` 或 `SimulationRunner::stop()` 结束记录，同步调用时用 `World::finish_recording()`。两者都会等待队列写完并报告写入错误。一次记录对应一个世界实例，停止后重新 `start()` 不会重新开启记录。需要新文件时创建新实例。

| 表 | 内容 |
|---|---|
| `metadata` | 版本、UTC 起始时间、场景名、步长、种子、坐标系、采样间隔、累计步数及完成标志 |
| `scene_config` | `json` 列保存含默认值的初始场景，可交给 `SceneLoader` 读取，省略记录开关 |
| `samples` | 每帧的回合、步数、实体数和末帧标志，空场景也有帧 |
| `entity_states` | 每个实体的位置、速度、姿态及帧内顺序 `ordinal` |
| `events` | 回合、事件序号、发生步数、类型、实体 ID 和 JSON 参数 |
| `checkpoints` | 回合、步数、已应用的最后一个事件序号和全部实体的有序 JSON 数组 |

SQLite 使用有符号整数，因此 `entity_id` 和 `seed` 以十进制文本保存，保留完整的 64 位无符号值。每回合的时间等于 `tick × dt`。

用 Python 标准库检查上面的批量记录。仅在 `complete=1` 时将文件视为完整记录。

```python
import sqlite3
from contextlib import closing

with closing(sqlite3.connect("file:recordings/run01.sqlite?mode=ro", uri=True)) as db:
    complete, dt = db.execute("SELECT complete, dt FROM metadata").fetchone()
    if not complete:
        raise RuntimeError("记录未完成")
    for tick, x, y, z in db.execute(
        "SELECT tick, x, y, z FROM entity_states "
        "WHERE episode_id=? AND entity_id=? ORDER BY tick", (0, "1")
    ):
        print(tick * dt, x, y, z)
```

## 事件回放与确定性验证

C++ 回放使用数据库格式 2。非默认雷达参数和模式时间表随场景及关键帧保存。采样动作、观测帧、评价标签和估计结果可另存到 [Python 实验记录](observations.md#实验记录)。C++ 回放校验的范围仍是实体状态和编辑事件。旧版格式 1 仍可用 SQL 分析轨迹，缺少回放所需的事件和关键帧。校验器只读打开已正常完成的格式 2 文件。

数据库的 `events` 表记录实体变更，包括调度回调通过 `World` 产生的变更。调度队列、回调函数、Python 事件列表和外部算法状态不写入关键帧。恢复后自动重建雷达任务，自定义任务需重新注册。

每个回合从原始场景开始。创建实体、删除实体、修改姿态和清空实体会按实际调用顺序写入 `events`，序号从 1 开始。暂停、倍速只控制现实时间，不计入物理事件。进入下一步前记录当前步的最终状态，因此同一步内的修改都能反映在采样和关键帧里。暂停期间，当前步在单步推进、恢复、重置或结束时写入。

关键帧间隔 `checkpoint_every_ticks` 默认 100 步，独立于采样间隔。每个回合的第 0 步和末步也生成关键帧。关键帧保留实体顺序、平台参数、位置、速度、姿态和传感器挂载。步长与种子从 `scene_config` 读取。雷达量测不写入数据库，从关键帧恢复后，最近一帧在下一次雷达采样时重新生成。

`--verify` 按初始场景逐步重演事件，不用关键帧修正结果。程序核对所有采样点的实体顺序和动态量（每分量绝对误差小于 `1e-8`），并逐个检查关键帧内容和事件序号。失败时返回非零退出码，并在发现状态差异时报告回合与步数。

下面的 C++ 示例展示同一步内先删除再复用实体 ID，以及从非关键帧时刻恢复并独立继续计算。

```cpp
#include "core/scene_loader.h"
#include "recording/simulation_replay.h"

int main() {
    auto scene = sim::SceneLoader::load("scenes/multi_target.json");
    scene.recording.enabled = true;
    sim::World world(scene);
    world.advance(100);
    world.remove_entity(2);
    world.create_entity({2, "replacement", {0, 0, 10}, {1, 0, 0}});
    world.advance(25);
    world.set_entity_attitude(2, {0, 0, 0.5});
    world.advance(75);
    world.finish_recording();

    const auto file = world.recording_path();
    const auto report = sim::SimulationReplay::verify(file);
    auto branch = sim::SimulationReplay::restore(file, 0, 137);
    branch->advance(10);  // 现在位于第 147 步
}
```

`restore(file, episode_id, tick)` 选取不晚于目标步的最近关键帧，只执行其后至目标步的事件。返回的世界关闭记录，后续 `advance()` 不再跟随原记录中的未来事件。`reset()` 恢复原始场景。恢复接口不会自动校验整库，分析外部记录时先运行 `--verify`。
