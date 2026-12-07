# 白光干涉测量工作台 · 开发手册

面向需要修改界面、调整算法、接入设备或维护发布包的开发者。最终版程序都在 `app/`。以下路径均相对于仓库根目录。

## 1. 开发环境和程序入口

使用 Windows x64 与 Python 3.10 或 3.11。在根目录执行：

```powershell
py -3.11 -m venv app/.venv
.\app\.venv\Scripts\python.exe -m pip install -e "./app[dev]"
.\app\.venv\Scripts\python.exe -m app --demo
```

根目录的双击启动文件调用 `app/start.bat`，由它选择便携运行时或源码虚拟环境。未准备源码环境时，启动脚本调用 `app/setup.bat`。Python 入口为 `app/main.py::main`，`app/__main__.py` 和 `app/run.py` 都将参数交给它。入口读取配置、初始化 Qt、应用主题并构建主窗口。可用 `--page live|search|fringe|reading|compute|assistant|sodium` 调试指定页面；`--demo` 和 `--image` 互斥。只有完整 `--demo` 会替换真实设备服务。用图片调试时请保持仪器断开。

## 2. 代码地图

| 位置 | 职责和修改入口 |
| --- | --- |
| `app/ui/main_window.py` | 组装服务、界面状态和页面，分派 Qt 事件，管理关闭和停车。顶部 `PAGES` 列出实际注册的七个页面。 |
| `app/ui/pages/` | `live.py` 相机与推理，`search.py` 寻中和目标读数，`fringe.py` 条纹位置与垂直参考，`reading.py` USB/OCR 读数，`compute.py` 厚度和报告，`assistant.py` 实验助手，`sodium.py` 钠灯。 |
| `app/ui/widgets/` 与 `app/ui/bridge.py` | 通用控件、视频坐标与 ROI、串口选择、助手设置、Qt 信号桥。 |
| `app/core/` | `config.py` 合并配置，`state.py` 管理共享状态与快照，`timeline.py` 记录会话事件，`tasks.py` 运行后台任务，`formatting.py` 管理显示精度。 |
| `app/services/` | 将设备与算法组合成页面可调用的功能。读数、搜索、目标读数和钠灯等长任务各自管理状态与取消。 |
| `app/engine/camera/` 与 `app/engine/hardware/` | 相机模式和采集、串口协议、电机命令队列、微分表原始信号、Windows 设备配置。 |
| `app/engine/vision/` | YOLO 封装、条纹检测和纹理分析、倾角/宽度/中心计算、OCR、钠灯调制度和厚度分布算法。 |
| `app/engine/control/` 与 `app/engine/measurement/` | 寻中状态机与控制策略、厚度计算、不确定度及保留的测量算法。 |
| `app/agent/` 与 `app/engine/agent/` | 对话运行时、工具注册、设备快照、检索证据、HTTP 模型提供方、内置实验知识。 |
| `app/models/`、`app/knowledge/`、`app/tests/` | 发布权重和来源、本地语料、软件回归测试。 |
| `app/distribution/`、`app/tools/` | Windows 便携构建和冒烟检查、钠灯录像离线分析工具。 |

主窗口创建相机、电机、读数等服务，以同样的服务接口接入 `services/demo.py::DemoRig`。工作线程或后台任务通过 `ui/bridge.py` 把帧、识别、读数和状态变更送回 Qt 线程。页面已有的后台入口是 `ctx.run_async`。耗时计算、串口等待和网络请求放到后台，Qt 控件更新留在主线程。推理改动应检查最新帧调度和取消逻辑，防止旧结果覆盖新的 ROI 或在停车后重新发出运动命令。

## 3. 各功能从哪里改

### 相机、条纹识别与玻璃片垂直参考

相机入口为 `services/capture.py::CameraService`，采集、曝光与画面变换下沉到 `engine/camera/`。识别经 `services/detect.py::DetectService` 到 `engine/vision/detector.py::YOLODetector`。实时显示和寻中共享 `services/search_observation.py` 提供的观察逻辑，条纹宽度等结果由 `services/fringe.py` 汇总。垂直参考由 `services/perpendicular.py` 管理，控件位于 `ui/widgets/perpendicular.py`。修改坐标或裁剪时，检查旋转、ROI、原始图、显示图和检测框的坐标一致性。OpenCV 采集数组采用 BGR，传给 Qt 或 RGB 算法时沿用现有转换。

### 电机寻中、目标读数及停止

`services/search.py::SearchService` 获取带时间戳的帧和识别结果，交给 `engine/control/center_control.py::CenterControlStateMachine`，再将命令经 `services/motion.py` 送到 `engine/hardware/motor.py`。目标读数采用 `services/target_reading.py::TargetReadingService`。修改控制逻辑时核对档位顺序、方向映射、超时、陈旧观测和重连。主窗口协调寻中、目标读数与钠灯运动互斥。关闭、取消、急停和串口异常路径要保留停车请求与迟到结果隔离。实际到位和停稳仍需设备侧验证。

### 微分表、厚度和导出

`services/reading.py::ReadingService` 汇合 USB 信号与相机 OCR。USB 数据走 `signal_device.py`、`signal_protocol.py` 和 `signal_micrometer.py`，Windows 驱动配置由 `signal_setup.py` 处理。OCR 模型配置位于 `engine/vision/micrometer_ocr.py`。新增读数来源时沿用现有数据回调，进入服务后用 mm，并保留采样时间和稳定状态。

`services/compute.py` 调用 `engine/measurement/thickness.py` 与 `uncertainty.py`。当前厚度函数使用有符号的 `(d2_mm - d1_mm) / (20 * (n - 1))`，输入读数和输出厚度均为 mm。修改公式前确认仪器传动比、实际动镜位移和往返光程的定义，并同步计算、校准、不确定度及报告。精度格式由 `core/formatting.py` 管理，报告应使用原始数值。常规导出在 `services/record.py`，Word 与结构化报告在 `services/report.py`。

`ui/pages/map.py` 和 `services/thickness_map.py` 仍保留厚度分布实现，厚度分布页当前未在 `PAGES` 注册。若扩展该功能，区分相对厚度起伏、标定后的相对起伏和具有已知基准的绝对厚度。

### 钠灯

`services/sodium.py::SodiumService` 编排只识别与固定方向扫描，`engine/vision/sodium_visibility.py` 的 `SodiumVisibility` 做逐帧调制度和条纹一致性判别，`BlurSequence` 管理模糊事件序列。当前流程读取软件锐化和对比度增强之前的画面，仍采用与预览一致的旋转、ROI 坐标。第一次停车后等待人工继续，停车后只采纳新读数。界面不计算波长。旧 YOLO 钠灯权重与旧计算代码可以用于历史对照。可用同一分析器回放本地录像：

```powershell
.\app\.venv\Scripts\python.exe -m app.tools.analyze_sodium_video "录像.mp4" --roi 40 30 320 120 --out "输出目录"
```

示例四个 ROI 数值依次为 `x y 宽 高`，按录像实际像素位置改。回放便于比较调制度曲线与事件判定，实际停车响应还需设备验证。

### 助手、知识库及 API 设置

`ui/pages/assistant.py` 调用 `agent/runtime.py::AgentRuntime`，会话能够读取状态、检索语料并执行已注册工具。`agent/tools.py::ToolRegistry` 定义参数类型、风险类别与执行入口。新增工具时，将参数检查和执行逻辑放在注册层。运动工具仍走人工确认、取消检查与设备服务，停止工具保留直接停车路径。

`engine/agent/provider.py` 实现 Chat Completions 请求与响应解析。普通会话从 `agent/runtime.py::make_provider` 读取 URL、模型和密钥，下一轮重新加载。`services/assistant_settings.py` 保存非密钥配置与密钥到不同的本地文件。`services/assistant_legacy.py` 处理显式单帧图像复核等功能，复核模型使用 `agent.llm.models.vision`。调试请求时使用伪造提供方，不输出密钥或用户数据。

`services/knowledge_corpus.py` 抽取本地文档并生成带来源的片段，`services/knowledge_index.py` 做检索。新增 Markdown 指南可放在 `app/knowledge/guides/`。额外 PDF 的清单位于语料模块的 `SOURCES`，本地缓存是 `app/data/knowledge/index.json`。调试语料加载后可重启应用刷新进程内索引。

## 4. 改配置和更换模型

配置顺序为 `config.v2.yaml` → `config/video_demo.yaml` 的设备预设 → `app/config.yaml`。旧预设键 `main_camera`、`reading_camera`、`yolo`、`auto_center` 在 `load_config()` 中适配到 `camera`、`reading`、`vision`、`search`。例如基础文件里的 `search.slow_gear` 是 10，合并设备预设后实际值是 9。新增参数时同步默认值、实际消费的页面或服务及其单位。检查 `load_config()` 的有效结果后再验证 UI。

| 权重所在位置 | 当前用途 |
| --- | --- |
| `app/models/releases/yolov8n_full2954_20261027.pt` | 当前默认白光条纹模型。 |
| `app/models/releases/yolov8n_human600_20261027.pt` | 白光备选模型。 |
| `app/models/current/best.pt` | 发布保留的历史白光模型。 |
| `app/models/micrometer/` 内三个 ONNX 文件 | 微分表 OCR 检测、方向分类和字符识别。 |
| `app/models/sodium/best.pt` | 历史钠灯 YOLO 权重，当前钠灯识别调用逐帧调制度算法。 |

白光权重替换须核对 `engine/vision/class_names.py`、中心和邻近条纹语义、输入尺寸及后处理。原有白光模型类别使用 `0=zero_order`、`1=near_fringe`。模型更新后应记录来源、类别、适用视场和 SHA-256。程序包资源由 `app/pyproject.toml` 声明，增加必要的数据文件时同时检查 wheel 和便携构建的资源收录规则。Git 只提交分发所需模型、来源说明和公开资源，用户配置、密钥、实验数据和运行输出保留在本地。

## 5. 调试、测试与打包

从根目录运行，Qt 使用离屏平台：

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\app\.venv\Scripts\python.exe -m pytest app/tests -q
.\app\.venv\Scripts\python.exe app/distribution/verify_portable.py
```

第二条验证命令面向 CPU 发布环境，检查白光推理、OCR、钠灯、知识检索、驱动资源和虚拟界面。修改相机、串口或驱动时先运行模拟测试；只有在相机、控制器和仪器均可用时才能验证实机行为。测试按模块查找，例如 `test_app_v2_demo.py` 覆盖完整演示，`test_app_v2_search.py` 覆盖搜索，`test_sodium.py` 覆盖钠灯扫描，`test_assistant_settings.py` 覆盖配置写入。

Windows 便携包构建需 Python 3.11+ 与 uv。从根目录可执行 `python app/distribution/build_portable.py --output "D:/interferometry-release"`。脚本将应用与 CPU 运行时打包并生成资源清单和 ZIP 校验值。改完发布入口后，从新目录解压并离线冒烟。向使用者发布源码时，可直接链接[使用手册](USER_GUIDE.md)和仓库的源码下载入口。
