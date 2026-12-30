# RadarRL

面向雷达资源管理算法的仿真平台。C++20 引擎推进固定步长的世界，模拟实体运动、雷达采样、漏检、虚警和合成 I/Q 信号。Python 控制每个决策周期是否采样，用 UKF、JPDA 和隐马尔可夫模型估计航迹与辐射源工作模式。

算法实验使用同步步进，只有调用 `step()` 才会推进仿真时间。实时演示使用独立的 `SimulationRunner` 线程。当前环境的奖励固定为 0，尚未实现 PPO 训练。

## Windows 快速开始

安装 Visual Studio 的“使用 C++ 的桌面开发”工作负载和 Windows SDK，准备 CMake 3.20+、Ninja、Eigen 3.3+ 和 64 位 Python 3.10+。在项目根目录激活 Python 环境后运行以下 PowerShell 命令。

```powershell
python -m pip install -r requirements.txt
# CMake 已能找到 Eigen3 时，跳过下一行。否则填入包含 Eigen/Core 的目录。
$env:EIGEN3_INCLUDE_DIR = "C:\libs\eigen3"
.\.vscode\build.cmd
$env:PYTHONPATH = "$PWD\build;$PWD\python"
python python/multirate_demo.py
python python/belief_demo.py
```

第一个示例按“采样、停采、恢复”运行三个周期。第二个示例输出两条航迹和五种模式的概率。添加 `--categorical` 可切换到混淆矩阵模型，与默认的合成 I/Q 接收机对照。

在 VS Code 中打开仓库根目录，用 `Python: Select Interpreter` 选择同一环境。按 `Ctrl+Shift+B` 构建，或在“运行和调试”中选择 `sim_demo`、`multirate_demo` 或 `belief_demo` 后按 `Ctrl+F5`。请使用仓库的 CMake 任务，单独编译活动文件会缺少头文件和链接库。

构建脚本通过 `vswhere` 查找 MSVC。机器专用的变量可以写入本地 `.vscode/build.local.cmd`，例如 `set "SIM_MSVC_VERSION=14.44"`。命令行可通过 `SIM_PYTHON` 指定解释器，VS Code 任务优先使用选中的解释器。切换解释器或工具链后，请使用新的构建目录或重新生成 CMake 缓存。

## 使用 CMake

仅运行 C++ 示例时，在已配置编译器的终端中执行以下命令。MSVC 使用 Windows SDK 的 `winsqlite3`，其他工具链需要 SQLite3 开发库。项目已包含 [nlohmann/json 3.9.1](third_party/nlohmann/json.hpp)。

```powershell
cmake -S . -B build-cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp
ctest --test-dir build-cpp --output-on-failure
.\build-cpp\sim_demo.exe --scene scenes/radar_stochastic.json --batch
```

在 x64 Native Tools 命令行中可追加 `-DCMAKE_CXX_COMPILER=cl`。构建 Python 扩展时追加 `-DSIM_BUILD_PYTHON=ON` 和 `-DPython_EXECUTABLE=...`，指定带开发头文件的解释器。CMake 会搜索该环境中 pybind11 或 PyTorch 附带的头文件。

## 回归测试

以下命令使用快速开始生成的 `build/` 和 `PYTHONPATH`。CTest 包含 C++ 测试和四组 Python 测试，第二行可单独运行 Python 用例。

```powershell
ctest --test-dir build -j 2 --output-on-failure
python -m unittest discover -s tests -p "test_*.py"
```

## 代码与文档

| 任务 | 入口 | 参考 |
|---|---|---|
| 调整场景、运动、事件和雷达 | [scenes](scenes)、[engine/core](engine/core)、[engine/sensors](engine/sensors) | [仿真引擎](docs/engine.md) |
| 修改信号模型和跟踪算法 | [engine/channel](engine/channel)、[python/perception](python/perception) | [观测与信念估计](docs/observations.md) |
| 设置决策周期与实验先验 | [python/env](python/env)、[python/experiments](python/experiments) | [环境接口](docs/observations.md#python-环境) |
| 记录轨迹与评估结果 | [engine/recording](engine/recording)、[python/evaluation](python/evaluation) | [C++ 回放](docs/recording.md)、[Python 实验记录](docs/observations.md#实验记录) |

策略和估计器只使用观测。真实模式和回波来源须显式开启 `capture_truth` 才会进入评价数据。构建产物、实验记录和本机配置不提交到 Git。
