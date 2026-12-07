# 白光干涉测量工作台 · 使用手册

适用环境为 64 位 Windows 10/11。软件可用于迈克耳孙干涉实验的相机预览、条纹分析、自动寻中、微分表读数、玻璃片厚度计算和钠灯条纹模糊位置记录。第一次使用建议先跑离线演示。

## 1. 下载、安装与启动

1. 安装 **64 位 Python 3.10 或 3.11**。
2. 从 GitHub 仓库选择 **Code → Download ZIP**，完整解压到可写目录，例如 `D:/Interferometry`。使用 Git 的用户也可克隆仓库。
3. 双击项目根目录的 `demo.bat`。第一次运行会联网安装依赖，Qt 和 PyTorch 下载可能需要较长时间。演示用合成条纹、虚拟电机与虚拟微分表，无需连接设备，也无需 API Key。
4. 连接真实仪器后，双击根目录的 `双击启动.bat`（也可用 `start.bat`）。更新源码后若启动失败，可重新运行 `app/setup.bat` 并查看安装输出。

也可以从项目根目录在 PowerShell 中运行：

```powershell
py -3.11 -m venv app/.venv
.\app\.venv\Scripts\python.exe -m pip install -e ./app
.\app\.venv\Scripts\python.exe -m app --demo
```

实测时去掉 `--demo`。如果只安装了 Python 3.10，将 `py -3.11` 改成 `py -3.10`。要用单张图片替代主相机输入，可用 `python -m app --image "图片路径.png"`，并让仪器保持断开。

## 2. 从相机到实验记录

### 2.1 相机、ROI 与条纹分析

1. 进入 **① 实时画面**，可用「扫描相机」确认编号。选择主相机，点「打开相机」。确认画面是实际干涉光斑。
2. 在画面中用 **Shift＋左键拖动**框选条纹区域（ROI）。尽量排除光斑黑边、反光过曝点和固定结构。如果旋转画面或切换分辨率，重新检查 ROI。
3. 在模型区域可选默认全量模型、人工确认数据训练的备选模型或自定义权重。点击「加载模型」，再点「开始识别」。置信度、IoU 和推理尺寸修改后点「应用推理参数」。
4. 在 **③ 确定条纹位置** 点击「测量条纹」，查看位置、宽度、间距与倾角等结果。可以把结果设为参考、记录当前结果并导出 CSV。相机显示缩放只改变预览大小，像素换算需要独立标定。

### 2.2 自动寻中与目标读数

1. 在 **② 搜索条纹** 选择电机的实际 COM 口和波特率（预设 9600）。连接后先「查询状态」，确认控制器响应。程序使用 `R/r/S/D/+/-/?` 串口协议。
2. 低速试动，核对正反转、行程和停止响应。档位 **1 最快、10 最慢**。在界面选择搜索方向、识别方式、速度和容差，再点「开始自动寻中」。有效预设为单向连续识别、接近中心档位 9、容差 15 px、寻中最长 600 s。
3. 目标读数模式需要微分表有有效读数。填入所需目标值（mm），确认运动方向与当前实验条件，再点「开始转动」。目标读数的配置上限默认 900 s。
4. 按 **Esc** 或点击对应停止按钮请求停车。串口已连接、命令已写出和机械确已停稳是三个不同状态，现场应确认实际停止。自动寻中、目标读数和钠灯扫描互斥。

玻璃片找垂直在 **③ 确定条纹位置**。选择「最左为极限」或「最右为极限」，点「开始 / 重置极限」，缓慢调节玻璃片。软件在最近有效轨迹中寻找受多帧支持的极限，到位提示默认容差 ±15 px。切换方向会重新积累参考。结果是当前观测范围内的条纹位置参考，需要结合光路判断垂直状态。

### 2.3 微分表读数

| 方式 | 操作 |
| --- | --- |
| **USB 直接信号** | 接入支持的 HID 微分表 `VID_C216&PID_010B`，关闭独立采集工具。在 **④ 读数** 选择仪器输出单位（mm、µm 或 inch），点击「开始信号读取与拦截」，按提示配置驱动，然后在仪器上开启连续传输。显示值统一为 mm。 |
| **第二相机 OCR** | 在 **④ 读数** 点「检测读数相机」，选择与主相机不同的编号。让 LCD 数字清晰且无反光，点「启动读数」。数字识别不稳时，检查小数点、符号和取景范围，必要时应用手动识别区域。 |

用「记录这次读数」留下测量点。USB 信号模式默认自动记录每条完整信号，可取消勾选。读取结束后停止对应模式。驱动被系统阻止时，可改用相机 OCR，错误细节见 `app/logs/signal-setup.log`。

### 2.4 玻璃片厚度与报告

1. 在实验要求的两个条件下找到中心条纹，分别记下微分表读数。
2. 打开 **⑤ 计算厚度**，用「当前读数 → d₁」「当前读数 → d₂」采集，也可手动输入 mm。按实验规程确定读数顺序，负值时先核对端点和方向。厚度计算会保留读数差的符号。
3. 点「计算厚度」，再点「把本次结果加入多轮」。重复测量完成后可「评定不确定度」。折射率和仪器误差应采用实际样品及仪器参数。
4. 厚度结果保留几位小数用「结果小数位」随时调（0～6 位），改完立刻按新位数重显结果、多轮表和统计；默认值来自 `config.yaml` 的 `measurement.thickness_decimals`。
5. 用此页按钮导出 CSV、JSON、Markdown 或生成 Word 报告。显示小数位是格式设定，只影响显示与导出文本，参与计算的一直是完整数值；测量精度由仪器、校准和实验条件决定。

### 2.5 钠灯条纹模糊位置

1. 在 **① 实时画面** 打开相机，框选条纹清楚、无过曝且无固定物体的区域。近竖直条纹至少需要 64×30 px 左右的有效区域，近水平条纹宽高要求互换。
2. 打开 **⑦ 钠灯拍频**。「只识别」可先观察清晰、过渡、模糊等状态和调制度曲线，只需相机。
3. 需要自动停车记录时，先连接电机和微分表，选「固定方向旋转 · 模糊停车测量」。从稳定清晰区域出发，核对方向和档位后开始。第一次模糊处停车并取得新读数，再点「继续寻找下一处」。经过新的稳定清晰段后，第二次模糊处停车并记录。
4. 此版本输出两处模糊读数（mm），波长需按自己的实验规程另行计算。阈值默认 0.05，模糊需持续默认 0.8 s；这里的调制度是图像判据。演示模式可熟悉页面，钠灯闭环使用实际条纹。

## 3. 修改参数并保存

界面参数适合当次调试；要保留启动默认值，编辑 `app/config.yaml`，保存为 UTF-8 并重启。文件不存在时可把 `app/config.example.yaml` 复制成 `app/config.yaml`。已有文件时在对应小节合并字段，每个顶层小节只写一次。YAML 使用空格缩进。项目根目录和 `app/` 是两个不同目录，配置应放在 `app/` 内。

配置按顺序合并：`app/config.v2.yaml` 提供基础值，`app/config/video_demo.yaml` 覆盖部分设备与识别值，`app/config.yaml` 最终覆盖。只写需要改的键；删掉某项覆盖值可恢复预设。相对模型路径以 `app/` 为基准。程序读取错误的 YAML 时可能回退到预设，改了却不生效时先检查路径、缩进和数据类型。

```yaml
camera:
  index: 0
  auto_mode: false
  resolution: [1280, 720]  # [宽, 高]，必须是设备支持的模式
  fps: 30
reading:
  camera_index: 1
  signal_unit: mm
motor:
  port: COM3                # 用实际 COM 口替换，也可用 auto
  baudrate: 9600
vision:
  confidence: 0.25
  iou: 0.70
  imgsz: 640
  device: cpu
search:
  tolerance_px: 15
  slow_gear: 9
measurement:
  refractive_index: 1.4586  # 示例值，按实际样品更改
uncertainty:
  confidence_level: 0.95
```

| 要调整什么 | 配置项与注意事项 |
| --- | --- |
| 字号、主题、画面方向 | `ui.font_scale`、`ui.theme`（`light` 或 `dark`）、`camera.angle_deg`（度）、`camera.zoom`（显示倍数）。 |
| 白光推理 | `vision.model_path` 指向兼容的 `.pt`；`vision.confidence` 为候选阈值，`vision.iou` 为检测框 NMS 阈值。降低置信度可能引入误检，增大 `vision.imgsz` 通常增加计算量。 |
| OCR 读数 | `reading.auto_roi`、`reading.roi`（归一化 `[x, y, 宽, 高]`）、`reading.min_score`、`reading.interval_ms`。使用固定 ROI 时将 `auto_roi` 设为 `false`。 |
| 寻中与钠灯 | `search.tolerance_px`、`search.stable_frames`、`search.max_seconds`、`search.target_max_seconds`；`sodium.modulation_threshold`、`sodium.stable_seconds` 和 `sodium.max_seconds`。时间单位以键名为准，超时不能替代物理行程限制。 |
| 厚度与不确定度 | `measurement.refractive_index`（无量纲且大于 1）、`measurement.micrometer_accuracy_mm`（mm）、`measurement.refractive_index_tolerance`（无量纲）、`uncertainty.confidence_level`（如 `0.95`）。 |

## 4. 实验助手的 API Key、URL 和模型名称

### 4.1 在界面设置

打开 **⑥ 实验助手 → API 设置**，填写下表三项后点「保存」。

| 字段 | 填什么 |
| --- | --- |
| **API 地址** | 服务商提供的 **Base URL**。DeepSeek 默认值是 `https://api.deepseek.com`。若服务商的兼容接口要求 `/v1`，URL 应保留该段，例如 `https://api.example.com/v1`。程序自行追加 `/chat/completions`，填写时请省略此末段。 |
| **模型名称** | 服务商返回的模型 ID。内置默认值为 `deepseek-chat`。换服务商时同时核对 URL、模型 ID 和密钥。在线工具调用需要兼容的 Chat Completions 接口与工具调用支持。 |
| **API Key** | 粘贴该服务的密钥。修改 URL 或模型时留空会沿用旧密钥，切换服务商时应填写新密钥。 |

保存会把 URL 和模型写入 `app/config.yaml`，把非空密钥写入 `app/config/secrets.yaml`。普通对话从下一轮起载入新设置。首次可发送一个简单的实验原理问题来确认连接。发送在线消息时，请求会发往你填写的服务地址；显式点击「发送单帧图像复核」会提交当前帧。

### 4.2 手动改文件或用环境变量

把以下设置合并到 **`app/config.yaml`**：

```yaml
agent:
  chat_mode: online
  llm:
    api_base: "https://api.deepseek.com"
    models:
      flash: "deepseek-chat"
      # vision: "换成服务商支持图像输入的模型 ID"
```

把密钥放入 **`app/config/secrets.yaml`**，可复制同目录的 `secrets.example.yaml`：

```yaml
deepseek_api_key: "这里填写自己的密钥"
```

或者在启动程序的同一个 PowerShell 窗口设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY = '这里填写自己的密钥'
.\app\.venv\Scripts\python.exe -m app
```

优先级为 **非空 `DEEPSEEK_API_KEY` → `app/config/secrets.yaml`**，换密钥后若依然鉴权失败，先检查旧环境变量。仅清除当前 PowerShell 的变量可执行 `Remove-Item Env:DEEPSEEK_API_KEY -ErrorAction SilentlyContinue`。文件中删掉 `deepseek_api_key` 或将值改为空字符串可清除文件密钥。密钥文件是本地明文，项目的 Git 忽略规则已覆盖，分享时仍请使用 GitHub 源码下载或仅复制明确要分享的文件。

将 `agent.chat_mode` 设为 `local` 并重启，可使用本地规则和资料的离线对话。离线演示始终使用本地对话。设备测量、厚度计算和本地报告无需模型密钥。

## 5. 模型、输出和常见问题

- **权重随源码提供。** 白光条纹默认全量 YOLO、人工 600 张备选权重和历史权重位于 `app/models/releases/` 与 `app/models/current/`。OCR 的检测、分类和识别三个 ONNX 文件位于 `app/models/micrometer/`。另保留一份历史钠灯权重，当前钠灯流程使用程序调制度分析。在线聊天模型由所填服务提供。
- **运行结果**在 `app/exports/`，演示结果在 `app/exports/demo/`，会话事件在 `app/exports/sessions/`，日志在 `app/logs/`。更新前建议保留自己的 `app/config.yaml`、`app/config/secrets.yaml` 和实验输出。
- **启动失败**时先从 PowerShell 执行启动命令并查看报错；确认 Python 是 64 位、目录可写、依赖安装已完成。
- **没画面或没识别**时检查相机是否被别的软件占用、选中的编号及分辨率是否可用、模型是否已加载、ROI 是否框住条纹。
- **助手报 401/403** 时检查密钥、服务权限和环境变量。报 404 时核对 Base URL 前缀和模型 ID，避免请求地址出现两次 `/chat/completions`。没有网络时可切到离线助手。

代码入口、模块和修改方法见[开发手册](DEVELOPER_GUIDE.md)。
