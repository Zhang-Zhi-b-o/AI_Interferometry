# 白光干涉测量工作台

用于迈克耳孙干涉实验的 Windows x64 桌面程序。此源码从 2026 年 11 月的百度网盘备份恢复，使用最终的 PySide6 工作台。

## 说明书

- [使用手册](USER_GUIDE.md)涵盖安装、实验操作、参数和 API 设置。
- [开发手册](DEVELOPER_GUIDE.md)涵盖代码结构、修改入口、测试和打包。

## 安装和启动

1. 安装 64 位 Python 3.10 或 3.11。
2. 下载源码 ZIP 并完整解压，或克隆仓库到可写目录。
3. 双击根目录的 `demo.bat`，用虚拟设备体验整个测量流程。连接真实仪器时双击 `双击启动.bat`，也可用 `start.bat`。首次启动会联网安装 Python 依赖，耗时主要取决于 Qt 和 PyTorch 的下载速度。

也可以在项目根目录用 PowerShell 安装和运行：

```powershell
py -3.11 -m venv app/.venv
.\app\.venv\Scripts\python.exe -m pip install -e ./app
.\app\.venv\Scripts\python.exe -m app --demo
```

运行实测时省略 `--demo`。拉取更新后可双击 `app/setup.bat` 重新安装依赖。

## 功能和设置

- 相机实时画面、ROI、图片与录像保存，YOLO 条纹识别及中心、角度、宽度、间距分析。
- 电机手动控制、自动寻中、目标读数及玻璃片找垂直。钠灯拍频使用条纹可见度分析和逐处模糊停车。
- 微分表 USB 直接信号与相机 OCR、厚度和不确定度计算、测量记录与 Word 报告。
- 本地知识检索和离线助手。在线助手可在界面填写自己的 API Key，测量和演示无需密钥。

条纹和 OCR 模型随源码提供。原有默认值与设备预设位于 `app/config.v2.yaml` 和 `app/config/video_demo.yaml`。在 `app/config.yaml` 中覆盖自己的相机、串口或测量设置，示例见 [config.example.yaml](app/config.example.yaml)。使用实际设备前按[工作台使用说明](app/README.md)核对型号、串口协议、行程与校准。

公开源码内置 Markdown 知识库和操作指南。如已取得论文、仪器说明或报告，可按 [本地语料文件清单](app/knowledge/papers/README.md)补充 PDF。日志、导出文件、用户设置和密钥保存在本机。

模型和设备组件的来源及授权见 [模型来源](app/models/MODEL_SOURCES.md)、[OCR 来源](app/models/micrometer/SOURCE.md)和[驱动说明](app/engine/hardware/vendor/README.md)。
