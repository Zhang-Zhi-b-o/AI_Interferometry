## 两次模糊记录与删除波长计算（2026-11-15）

- 界面仅保留第一次模糊与第二次模糊读数；删除中间读数、差值卡与波长卡。
- 第一次停车等待继续，经过清晰段后记录第二次模糊并结束，不再寻找第三次。
- 删除波长计算模块及服务调用，结果仅含两次读数、记录与采集参数，完成事件为 `sodium_two_blur_measurement`。历史日志保持原样。

## 关闭微分表读数未更新自动停车（2026-11-15）

- 按用户要求移除钠灯设备检查中的读数1.5秒新鲜度停车条件，启动、扫描、继续均不再受该条件阻止。
- 回归使用60秒前的读数启动，持续扫描超过1.5秒仍运行；设备明确断开仍停止。保留停车后新读数和停车确认校验，不用旧值生成记录。

## 自动停车与运行时限修复（2026-11-15）

- 有效模糊帧没有周期峰也刷新识别存活时间；修复低调制度持续超过1.5秒、或暂停等待继续时误触发识别超时的问题。
- 新增稳定确认1.8秒（超过识别看门狗期限）、随后在模糊画面暂停1.7秒的回归，验证仍可正确停车记录且保持等待继续。
- 自动寻中/目标读数默认900秒，钠灯每段3600秒，为各自界面现有最大值。设备新鲜度、确认延迟和停车读数等待不改变。
- 本次未操作真实电机；日志中亦存在串口命令发送失败，不能据此认定全部现场停车均源于超时。

## 截图误判修复（2026-11-15）

- 算法 `sodium_modulation_v3_frame`，仍逐帧独立判断。默认模糊阈值从0.004改为0.05，清晰门槛为0.10，并要求多数条带支持相同周期。GUI、服务、配置与离线回放默认值同步。
- 用户截图显示无明显条纹时分数0.03099、明显条纹时0.45589，旧门槛把两者都判清晰。新默认分别对应模糊与清晰。
- 新增相近分数的合成图回归，以及条带周期不一致的纹理误判回归。未获得两张截图对应的原始相机帧；合成验证不代表原帧重放或实机停车精度验证。
- 改动仅在源码，未重新打包便携版。以下为先前版本记录。

# 钠灯逐帧独立识别更新（2026-11-15）

- 算法标识 `sodium_modulation_v2_frame`；每帧重新选择有效条带与频谱峰，去掉历史参考和0.35秒中值滤波。
- 均匀有效画面无需历史参考即可判为低调制度；过暗或过曝返回无法判断。清晰判断要求当前帧存在周期峰。
- 保留停车的多帧持续确认，自动测量仍需从清晰区开始。图像判断的物理准确性仍待现场验证。
- 启动被阻止时，按钮下方持续显示原因。仅更新源码，未重新打包。

# 发布验证（2026-10-31）

## 钠灯程序分析源码更新（2026-11-14，尚未重新发布便携包）

- 钠灯测量与只识别均切换为 `SodiumVisibility`，不再加载钠灯神经网络权重；白光和OCR功能沿用原模型。
- 43项相关算法、控制、UI和相机回归测试通过。随后新增缓存画面过期回归，8项预览/UI测试全部通过（含该新增项）。覆盖双方向三次停车、手动继续、清晰段重新允许计数、取消竞态、停车写入确认与新读数、过曝失效、原始分析帧及ROI旋转。
- 7份现有录像按10 Hz回放同一应用算法，共5117个采样画面，测试ROI为原录屏xywh=(565,390,180,40)。3份机转模糊片段分别在第一段37.0秒、中间36.6秒、后端62.6秒触发一次稳定低可见度事件；两份清晰片段未触发。手转中间9.5秒触发；手转前后两端片段未触发，片头缺少清晰参考且后续低谷未满足当前稳定判据，不能据此声称覆盖所有手转场景。各时间从各自片头计算。
- 阈值0.004、稳定时间0.8秒；这些是稳定低可见度触发点，不是此前离线曲线的唯一最低点。回放输出在项目 `钠灯视频/可见度分析_20261114/应用算法回放/`。样本与调参来自同一采集批次，不是独立精度验证。
- 两种模式与完整主窗口已离屏渲染核对；核心/UI/适配代码静态检查通过。发布自检脚本沿用原有的运行时路径初始化导入顺序，E402单独豁免后检查通过。Git差异空白检查通过。
- 未连接或操控真实相机、电机和微分表；实际停车延迟、方向、现场曝光、读数稳定时间与物理精度仍待实机验证。旧版便携包仍保留发布时的钠灯模型流程，本次仅更新本地源码。

- 在基于最新 GitHub 主分支的隔离工作区运行 `python -m pytest app/tests -q`：243 passed，3 subtests passed。
- 源码入口 `python run.py --demo --screenshot ...` 正常退出并生成界面截图。
- 使用 `pip wheel . --no-deps --no-build-isolation` 构建安装包成功；解包后通过 Python `-I` 隔离模式从安装包运行离线演示，正常生成截图。
- 安装包与 Git 文件清单包含 3 份 YOLO 权重、3 份 OCR 模型、11 份知识 PDF 及微分头信号模块。
- 发布文件扫描未发现常见格式的真实 API 密钥；未包含用户配置、密钥文件、日志或测量输出。
- Windows 首次安装脚本会创建虚拟环境并安装依赖；本次未在全新 Windows 系统上重新下载全部依赖。

软件测试和合成演示不证明物理测量精度；相机、电机、微分头驱动、标定和在线 API 仍需在使用者设备上配置与确认。

## Windows portable release 2.1.0 (2026-11-12)

- 329 application regression tests and 5 subtests passed with the bundled CPU Python 3.11 runtime.
- Separate clean source checkout: white-light YOLO, sodium YOLO, all OCR models, local knowledge retrieval and demo/assistant UI loaded successfully.
- Repeated that offline smoke check after moving the complete runtime/application to a new directory containing Chinese characters and a space; passed.
- Signed micrometer driver verified; driver resource included without installing or changing any hardware during release QA.
- API settings save/preserve-key tests passed. Personal configuration, actual API keys, logs, exports and caches excluded from the published source and portable application.
- Fresh-machine driver installation, real camera/OCR accuracy, motor motion and metrological calibration remain dependent on the recipient's hardware; not validated by this software smoke check.

## Windows portable release 2.1.2 (2026-11-13)

- Rebuilt the portable bundle from the current main branch (version 2.1.2) with the same CPU Python 3.11 runtime and the pinned dependency list.
- `app/distribution/build_portable.py` now drops the `pip`/`setuptools` lines that were pinned to the build machine's local wheel paths, so the bundle can be rebuilt on any machine.
- Offline smoke check with the bundled runtime passed: white-light YOLO, sodium YOLO, OCR model, local knowledge index, micrometer driver resource, and demo/assistant UI; the window started on the offscreen platform.
- Thickness display precision confirmed in the bundle: `thickness_mm` renders as two decimals while stored records keep the raw numeric values; micrometer readings stay at three decimals.
- No personal `config.yaml`, `secrets.yaml`, logs, exports or caches are included, and no API key is embedded.
- Real camera/OCR accuracy, motor motion, driver installation and metrological calibration remain dependent on the recipient's hardware.
# 2026-11-14 微分头通道恢复

- 现场修复前：10 个 Interception 通道均返回 WinError 1，已有 KeyboardClass17–21；旧 sc stop 恢复返回 1052。
- 采用 interception-driver-fix v0.5.2 的键盘别名方案，移植创建逻辑，保留 BSD 许可证与来源。不添加鼠标别名，不修改设备 ACL。脚本放在 Program Files，SYSTEM 开机任务运行后退出。
- 无绑定通道时，应用释放探测句柄，申请管理员确认，应用修复、仅重启 C216:010B，然后限时重连；正常连接不申请权限。
- 25 项相关测试通过，包含修复重试、取消授权、句柄释放、启动任务参数、C# 编译和读数服务。
- 获用户明确授权后已在本机应用，无需重启 Windows，实机连续 3 次打开、释放和重新打开成功，硬件 ID 为 HID\VID_C216&PID_010B&REV_2531。键鼠类过滤器仍为 kbdclass/mouclass。
- 三轮各 1 秒采集期间无数据包，连续传输实际读数及下次系统启动后的任务执行尚未验证。
