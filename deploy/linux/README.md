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

使用 PostgreSQL 管理账号运行应用的账号工具。例如从 `/srv/hawkeye/current` 执行：

```bash
sudo -u postgres env HAWKEYE_AUTH_ADMIN_POSTGRES_URL=postgresql:///hawkeye \
  /srv/hawkeye/current/.venv/bin/python -m web.accounts create admin --role admin
```

媒体目录与数据库分别备份。数据库通过 `pg_dump -Fc hawkeye` 制作可恢复的备份，迁移已有运行时需要同步保留媒体目录中的运行 UUID。
