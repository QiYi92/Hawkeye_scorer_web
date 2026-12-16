# Debian ARM64 部署

应用由 systemd 运行，PostgreSQL 15 通过本地 Unix socket 连接。Linux 用户和数据库登录角色均为 `hawkeye`，使用 peer 认证。用数据库管理员创建独立数据库 `hawkeye`，先应用 `sql/postgresql/001_initial.sql`，再应用本目录的 `grants-postgres.sql`。迁移由管理员执行。应用服务账号只获得脚本列出的权限。

首次部署应先准备 `/srv/hawkeye/python/bin/python3.12`、Git 工作目录 `/srv/hawkeye/repo`、FFmpeg、中文字体和可写的 `/var/lib/hawkeye/data`。四份模型存放在 `/var/lib/hawkeye/models/<清单 SHA-256>` 并保持清单中的相对路径。清单是 `deploy/linux/models.sha256`。

把两个 service 文件安装到 `/etc/systemd/system/` 后执行 `systemctl daemon-reload`。基于 `environment.example` 创建 `/etc/hawkeye/web.env` 和 `/etc/hawkeye/worker.env`，均使用 root 所有及 0600 权限。Nginx HTTPS 通过模板配置实际域名和证书。仅通过 SSH 隧道测试时可在 Web 配置中设 `HAWKEYE_INSECURE_LOCAL_AUTH=1`，并将 `HAWKEYE_PUBLIC_ORIGIN` 设成准确的浏览器回环地址和端口。HTTPS 上线前移除该调试开关。

从有维护权限的部署账号执行：

```bash
git -C /srv/hawkeye/repo pull --ff-only origin main
/srv/hawkeye/repo/deploy/linux/deploy.sh prepare
/srv/hawkeye/repo/deploy/linux/deploy.sh activate <上一步输出的完整提交SHA>
```

先结束当前计分并验证数据库迁移兼容性，再执行 activate。启动检查验证回环登录页和系统服务状态。上线还要检查登录、一次计分及历史查询。可对上一版已准备的提交执行 activate 来回滚应用。数据库恢复按对应迁移的备份执行。

## GPU 监控

GPU 与显存指标由 Web 服务账号读取，多张显卡会分别显示。NVIDIA 部署可在服务器上执行以下命令，确认该账号能读取显卡名称、占用率和显存容量。

```bash
sudo -u hawkeye nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
```

AMD 需要 amdgpu 驱动公开 `/sys/class/drm/card*/device/gpu_busy_percent`。如果系统或容器看不到显卡，页面会显示无可读数据。监控读数和 Worker 的推理设备分别由驱动可见性和 Worker 的运行配置决定。

## RK3588 NPU

`ver1.0.7` 可用 RKNN 运行 YOLO11 姿态检测。精细复核的分割、深度和 SCHP 继续使用 PyTorch，RK3588 上默认走 CPU。RKNN 使用系统的 `librknnrt.so`，部署虚拟环境无需安装 RKNN Toolkit Lite2。开启前需要与板卡运行库匹配的编译模型，并用同源回放验收。现有 CPU 部署沿用 `HAWKEYE_DEVICE=cpu`。

### 编译姿态模型

在装有项目推理依赖和 ONNX 的开发环境，从项目的姿态权重导出静态 ONNX。常见 16:9 视频使用 `384 640`，与 PyTorch 在该画幅上的 640 矩形输入尺寸相符。其他画幅按实际输入核对填充后的形状。

```bash
python runtime/scripts/export_rknn_pose.py onnx runtime/yolo11n-pose.pt /tmp/yolo11n-pose.onnx --size 384 640
```

把 ONNX 文件交给匹配板卡运行库的 Toolkit2 环境。运行库为 1.6.0 的板卡使用 Rockchip Toolkit2 v1.6.0 的 Linux x86_64 Python 3.10 或 3.11 wheel。以下命令生成未经 INT8 量化的模型。SDK 精度和固定输入填充仍可能造成数值差异。 [Rockchip Toolkit2 v1.6.0 安装包](https://github.com/rockchip-linux/rknn-toolkit2/tree/v1.6.0/rknn-toolkit2/packages)

```bash
python runtime/scripts/export_rknn_pose.py rknn /tmp/yolo11n-pose.onnx /tmp/yolo11n-pose.rknn --target rk3588
```

将编译产物安装到 `/var/lib/hawkeye/models/rk3588/yolo11n-pose.rknn`，让 `hawkeye` 可读。在这台以 `render` 为 NPU 设备组的服务器上，用 `sudo systemctl edit hawkeye-worker.service` 为 Worker 添加组权限。

```ini
[Service]
SupplementaryGroups=render
```

在 `/etc/hawkeye/worker.env` 设置以下值，再重启 Worker。若设备节点的所属组不同，请按板卡实际设置。显式请求 RKNN 时，模型、运行库或设备初始化失败会在任务日志中报错。

```ini
HAWKEYE_DEVICE=rknn
HAWKEYE_RKNN_POSE_MODEL=/var/lib/hawkeye/models/rk3588/yolo11n-pose.rknn
HAWKEYE_PROFILE=1
```

### 开启 NPU 监控

若 Web 账号无法读取 `/sys/kernel/debug/rknpu/load`，从发布目录安装一个独立的采样服务。它每秒把该文件的内容发布到 `/run/hawkeye-npu/load`。系统服务使用 root 所有的脚本，快照目录和文件仅对 root 和 `hawkeye` 组开放。Web 服务继续以普通账号运行。

```bash
sudo install -d -m 0755 /usr/local/libexec
sudo install -o root -g root -m 0755 deploy/linux/npu-monitor.sh /usr/local/libexec/hawkeye-npu-monitor
sudo install -o root -g root -m 0644 deploy/linux/hawkeye-npu-monitor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now hawkeye-npu-monitor.service
sudo -u hawkeye cat /run/hawkeye-npu/load
```

Web 性能页显示各核心和最繁忙核心的使用率。24 小时记录与算法运行记录显示最繁忙核心的占用。停用采样服务或快照超过 5 秒后，页面将显示采样缺口。若无快照，先确认宿主机已挂载 debugfs 且 root 能读取内核计数器。

### 同源验收

用 Worker 的服务账号及相同设备组，在同份 TS 上分别运行 `--device cpu` 和 `--device rknn --rknn-pose-model /var/lib/hawkeye/models/rk3588/yolo11n-pose.rknn`，均启用 `--profile` 并指定不同输出目录。先核对 `timing.jsonl` 的事件签名，再比较 `pose`、`wall_seconds`，以及实时任务的 `capture_drain`。确认日志显示姿态设备为 `rknn`，并观察计分过程中 NPU 核心曲线。若逐事件精度未达到现场要求，将 Worker 切回 CPU，采样服务可以独立运行。

使用 PostgreSQL 管理账号运行应用的账号工具。例如从 `/srv/hawkeye/current` 执行：

```bash
sudo -u postgres env HAWKEYE_AUTH_ADMIN_POSTGRES_URL=postgresql:///hawkeye \
  /srv/hawkeye/current/.venv/bin/python -m web.accounts create admin --role admin
```

媒体目录与数据库分别备份。数据库通过 `pg_dump -Fc hawkeye` 制作可恢复的备份，迁移已有运行时需要同步保留媒体目录中的运行 UUID。
