# 鹰眼计分台

Demo16 的独立 Web 项目。操作员可以从浏览器启动和停止计分、查询运行与成绩、播放触地片段，并下载该次运行的 Excel。计分仍使用 Demo16 默认的姿态识别与 Demo15 fusion 落点复核。待复核记录可以带估计分数或留空。

首版面向单固定机位和一个 Windows Server 工作进程。浏览器显示标记后的触地回放。视频源支持 RTSP 和服务器上的 TS 分段。SQL Server 保存运行与成绩，Windows 本地目录保存视频和 Excel。

- [系统设计](docs/System%20Design.docx)
- [界面设计规范](DESIGN.md)
- [登录系统设计](docs/Hawkeye%20Authentication%20Design.docx)
- [Windows Server 部署与验收](deploy/Windows%20Server.md)
- [Debian ARM64 与 PostgreSQL 部署](deploy/linux/README.md)
- [RK3588 NPU 推理与性能监控](deploy/linux/README.md#rk3588-npu)
- [SQL Server 初始化脚本](sql/001_initial.sql)

## 本地启动

使用 Python 3.12。先在目标 SQL Server 创建空数据库，依次执行 `sql/001_initial.sql`、`sql/002_auth.sql`、`sql/003_history.sql` 和 `sql/004_segment_counts.sql`，并按部署指南授予应用权限。Web 服务只需 Web 依赖。计分工作进程另外需要 PyTorch、推理依赖和 FFmpeg。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
# 先按 PyTorch 官方命令安装匹配的 torch 与 torchvision，再安装推理依赖。
.\.venv\Scripts\python.exe -m pip install -r requirements-engine.txt
Copy-Item deploy/settings.example.ps1 deploy/settings.local.ps1
```

在 `deploy/settings.local.ps1` 配置数据库、HTTPS 站点源地址、CSRF 密钥、存储目录和 RTSP 地址。在两个终端分别运行以下命令，并通过 IIS 的 HTTPS 地址访问。

```powershell
.\deploy\Start-Hawkeye.ps1 -Role Web
.\deploy\Start-Hawkeye.ps1 -Role Worker
```

在 VS Code 按 **F5** 启动 **Hawkeye Web + Worker**。它读取 `.env.local`，一起启动网页和计分进程，并启用仅允许回环访问的调试登录。浏览器访问 `http://127.0.0.1:8016`。**Hawkeye Web** 可用于只调试网页，计分任务会等待 Worker 领取。在 macOS 或 Linux 上从终端运行时，可显式设置 `HAWKEYE_INSECURE_LOCAL_AUTH=1`，再用同一回环地址和端口启动 Uvicorn。ODBC 连接需要对应平台的驱动。

## 账号管理

在管理终端临时设置 `HAWKEYE_AUTH_ADMIN_CONNECTION` 为授权的 SQL Server 管理连接。运行 `python -m web.accounts create admin --role admin` 并在提示中输入临时密码。新密码须为 9–128 个字符，至少包含一个英文字母和一个数字。首次登录须在 24 小时内修改密码。运维可用同一命令模块的 `create`、`reset`、`enable`、`disable` 和 `role` 管理账号。

## 视频流总览

在 VS Code 选择 **Hawkeye Web** 启动站点。Web 进程需能在 PATH 中找到 FFmpeg。配置 `HAWKEYE_RTSP_URL` 可预填现有机位地址。可在站点直接输入完整的 RTSP 地址。地址省略端口时，RTSP 使用 554。

在总览页输入 RTSP 地址，点击「播放」可试播，点击「保存」将地址应用于实时预览和实时计分。地址保存在 `HAWKEYE_DATA_DIR/preview-source.json`，Web 服务读写，计分 Worker 在领取每次运行后读取一次。尚未保存地址时，使用 `HAWKEYE_RTSP_URL`。配置 `HAWKEYE_REPLAY_DIR` 时，计分使用指定的 TS 回放目录。要实际计分，请在 VS Code 启动 **Hawkeye Web + Worker**。

## 记分进度

「总片段」在接收有效视频片段时累计。「片段处理队列」包含尚未完成识别的片段，识别结束时扣除。片段统计以段为单位，启用片段计数前的运行显示「—」。「完成记分」统计状态为「已计分」的降落记录，单位为条。

## 性能监控

侧栏的「性能监控」采集运行 Web 服务的部署机资源，每秒读取 CPU、GPU、物理内存和显存占用率。实时页显示 CPU 型号、内存容量、内存占用量，并按显卡分别展示型号、GPU 使用率及显存占用量。内存和显存占用采用 GiB 折线图。Apple Silicon 显示驱动报告的 GPU 共享内存用量。普通秒级趋势数据保存在内存，分钟和小时均值、峰值保存在 `HAWKEYE_DATA_DIR/.performance.sqlite3`，可在「24 小时记录」中查看。服务离线期间显示缺口。

「算法开启时性能记录」每 10 秒保存一次 Demo16 执行期间的占用率及采样阶段，保留最近 24 小时。计分排队时和算法退出后不会写入该表。该视图从启用后开始记录。

macOS 使用系统 GPU 计数器。Linux 和 Windows 优先使用驱动提供的 `nvidia-smi`。Linux 也支持 AMD amdgpu 的 `gpu_busy_percent`，Windows 可回退到 GPU Engine 性能计数器。GPU 指标由驱动和服务账号权限决定，无可读值时页面会给出提示。按项目现有配置每台部署机使用一个 Web 服务进程采样。

### 双卡计分和同源回放

Worker 使用 `HAWKEYE_DEVICE=auto` 且能看到至少两张 CUDA 卡时，将显存容量最大的卡分给精细复核，第二张分给姿态检测。运行日志会显示两个设备。可分别设置 `HAWKEYE_DEVICE` 和 `HAWKEYE_REVIEW_DEVICE` 指定 CUDA 设备，或设置 `HAWKEYE_REVIEW_DEVICE=same` 共用姿态设备。CUDA 编号以 Worker 进程可见的设备为准。

设置 `HAWKEYE_PROFILE=1` 后，完成的任务在运行目录生成 `timing.jsonl`。同一份 TS 可以先跑串行导出、无缓存的单卡基线，再跑双卡。以下为 300 秒回放示例，请替换设备号和目录，输出目录须为空。

```text
python runtime/scripts/run_demo16.py --replay-dir replay --stream-duration 300 --device cuda:0 --review-device same --serial-publish --review-cache-mib 0 --profile --output baseline
python runtime/scripts/run_demo16.py --replay-dir replay --stream-duration 300 --device cuda:1 --review-device cuda:0 --profile --output optimized
```

先比较 `events` 中的触地帧、确认帧、落点、分数与成绩状态，再比较两次的 `wall_seconds` 和 `first_result_seconds`。实时任务还可查看收流结束后至算法完成的 `capture_drain`。阶段计时包含重叠与嵌套，分别用于定位排队、解码、模型推理和导出开销。

未调优时常规人体解析默认逐帧运行。对同一台服务器上的代表性录像，用 `--review-schp-batch 2 --verify-review-schp-batch` 逐裁剪比较标签。通过后去掉验证参数，单独测量批量推理耗时，并用 `HAWKEYE_REVIEW_SCHP_BATCH=2` 启用。批大小也支持 4，鞋部补救和落点精修继续逐帧执行。批量推理显存不足时，该片段会恢复逐帧解析。

从 ver1.0.9 起，pose 流程在片段封存后独立调度复核，仍保留触地后 4.5 秒画面（断流或视频结束时使用已有画面）。复核和导出按事件顺序提交成绩。可用内存达到 3 GiB 且复核使用 CPU 或独立设备时，主复核进程提前加载模型。启动时可用内存低于 4 GiB 时最多保留 2 个未发布事件，否则最多 6 个。达到上限时姿态分析会等待，接收继续写入磁盘，请关注缓存盘剩余空间。

双 CUDA 卡可启用 `HAWKEYE_DRAIN_ON_POSE_DEVICE=1` 或 `--drain-on-pose-device`。姿态识别期间有复核积压且可用内存和姿态卡空闲显存均达到 4 GiB 时，允许姿态卡辅助复核。姿态结束后沿用双卡清队列策略。辅助复核显存不足时，失败事件交回主卡重试并停用辅助复核。RK3588 使用单路 CPU 复核，姿态设备仍由 RKNN 配置决定。

开启 `HAWKEYE_PROFILE=1` 后，查看 `timing.jsonl` 的 `stage_seconds`。其中 `review_init` 包含预加载进程启动时间，`review_backpressure` 统计队列满时的入队等待，`review_queue` 统计入队后等待分配的时间，`review_wall` 统计复核执行，`export_backpressure` 统计复核完成到开始导出的等待。并行阶段耗时有重叠，总耗时以 `wall_seconds` 为准。

## ver1.0.11 单事件并行复核

在双 CUDA 服务器上，使用 `HAWKEYE_REVIEW_MODE=optimized`、`HAWKEYE_SEG_BATCH=8`、`HAWKEYE_DEPTH_BATCH=4`、`HAWKEYE_REVIEW_SCHP_BATCH=4` 可复现本次测试配置。优化模式默认使用 3 个场景预处理线程，按顺序执行相机配准和靶盘跟踪。通过 `HAWKEYE_SCENE_WORKERS`（0 至 8）调整，0 关闭。独立姿态卡负责深度预测，主复核卡执行分割和人体解析。`HAWKEYE_DEPTH_ON_POSE=0` 可关闭分卡，启用双路清队列时也会关闭分卡。姿态卡空闲显存低于 2 GiB 或 25% 时回到主卡。默认 auto 仍要求离线调优验收。

2026-12-17 在 RTX 3070 和 RTX 3060 上对同一个 5.43 秒片段各运行一次，单帧基线 63.80 秒，相同批大小下单卡复核和串行场景分析耗时 57.15 秒，双卡并行复核耗时 41.45 秒。三次事件签名一致。计时中的 scene_prepare 为各线程累计工作时间，scene_tracking 为有序跟踪时间，scene_wait 为消费端等待场景结果的时间，三项有重叠。

## ver1.0.10 复核批处理与验收

Worker 和 Demo16 命令行共用下列环境变量。显式命令行参数优先。

| 环境变量 | 默认 | 用途 |
| --- | --- | --- |
| HAWKEYE_REVIEW_MODE | auto | reference 强制单帧，optimized 以批大小 2 开始，auto 在 CUDA 上读取通过验证的配置 |
| HAWKEYE_SEG_BATCH | auto | 两路分割共用批大小 |
| HAWKEYE_DEPTH_BATCH | auto | 深度批大小，大于 1 时启用独立预取线程 |
| HAWKEYE_REVIEW_SCHP_BATCH | auto | 人体解析批大小 |
| HAWKEYE_REVIEW_PREFETCH | 2 | 深度预取 1 至 4 批，内存余量低于 2 GiB 时收缩至 1 |
| HAWKEYE_REVIEW_CACHE_MIB | auto | 每次运行的解码缓存预算，双路均分。自动预算取可用内存的 1/8，16 GiB 以下主机上限 512 MiB，其余上限 4096 MiB。0 禁用 |
| HAWKEYE_VERIFY_INFERENCE | 0 | 设为 1 对离线回放执行基线和候选对照，结束后才发布通过校验的结果 |

批大小可显式指定 1、2、4、8。显式指定任何一项会跳过自动配置，auto 模式下其余项取 1。RK3588 CPU 默认单帧。开启 HAWKEYE_PROFILE=1 可在性能监控查看最近一次复核的耗时、批次和吞吐量。timing.jsonl 中 reviews 记录逐片段数据，分割批次包含 640 跟踪与 960 补检两路。CUDA Event 时间包含同一流上重叠任务的影响。阶段计时不能直接相加。

### 同源对照与 CUDA 调优

使用与 Worker 相同的系统账号和 Python 环境，指定同一批封存的 TS 文件。下例假设姿态设备为 cuda:1，复核设备为 cuda:0。输出目录需为空。离线验证期间关闭辅助复核。

```bash
python runtime/scripts/run_demo16.py --device cuda:1 --review-device cuda:0 --verify-inference --replay-dir replay --stream-duration 60 --output compare60
python runtime/scripts/run_demo16.py --device cuda:1 --review-device cuda:0 --tune-review --replay-dir replay --stream-duration false --output calibration
```

调优依次以 1、2、4、8 作为三个模型的统一批大小，每组最多回放三次。事件差异、推理降级或复核后可用显存低于 20% 会淘汰候选。至少 100 个事件且分辨率统一时，将总耗时中位数优于基线的最快配置写入 ~/.cache/hawkeye。按设备、模型摘要、运行库版本和预取设置匹配，输入尺寸变化时回到单帧。验证记录见 verification.json。正式部署前用独立的 60 秒及 300 秒录像各重复三次，比较事件、首条成绩、总耗时及峰值显存。可设置 HAWKEYE_REVIEW_MODE=reference 回到单帧路径。

### 本地 CPU 性能对照

2026-12-17 使用同一段 5.43 秒历史标注视频转码回放，包含一个降落事件和 161 帧复核画面。开启计时后，单帧路径耗时 147.40 秒，批大小 2 耗时 132.20 秒。分割及深度估计均从 161 批降至 81 批，人体解析从 108 批降至 65 批。两组事件签名、Excel 数据与 ver1.0.9 相同。另一次独立回放中，ver1.0.9 耗时 130.66 秒，新版批大小 2 耗时 132.32 秒。单个样本的计时存在波动，双 CUDA 和 RK3588S 的吞吐量需分别实测。

## 历史记分

「历史记分」列出已结束的运行，可查看成绩、触地回放和归档日志。运行耗时按任务从实际开始到结束计算，以秒显示。每次运行保留最近 500 条调试日志，启用归档前已经结束的运行可能没有日志。删除会永久移除该次运行、降落成绩、原始与回放视频、Excel 和运行日志。Web 数据库账号需有权删除两张计分表中的记录。升级现有数据库时只需追加执行 `sql/003_history.sql`。

## 运行文件

`HAWKEYE_DATA_DIR/<运行 UUID>/` 下保留 `成绩.xlsx`、Demo16 原始 MP4 和 `browser/` 下的 H.264 副本。浏览器查询 SQL Server，Excel 和原始视频用于存档及恢复。正常结束会清理已接收的临时 TS。RTSP 保留现有的断流重连行为。停止接收后，工作进程仍会处理已接收的视频和未完成的片段。

`runtime/` 是源仓库 Demo16 的代码和配置快照。原始提交为 `8cecd0d`，SCHP 上游提交为 `eb84c432cc697f494d99662a05f2335eb2f26095`。Worker 从本项目的 `runtime/` 加载算法、配置和四份模型权重，部署目录可以单独运行。版本库忽略权重文件，通过 Git 分发时请随部署包提供以下四份权重。

| 源项目文件 | Web 项目文件 |
| --- | --- |
| `yolo11n-pose.pt` | `runtime/yolo11n-pose.pt` |
| `yolo26n-seg.pt` | `runtime/yolo26n-seg.pt` |
| `models/yolo26n-depth.pt` | `runtime/models/yolo26n-depth.pt` |
| `models/exp-schp-201908261155-lip.pth` | `runtime/models/exp-schp-201908261155-lip.pth` |

部署时携带整个项目目录及权重。`runtime/requirements-demo15.lock.txt` 记录源项目的验证版本。
