# Windows Server 部署与验收

## 安装依赖

准备 Windows Server x64、Python 3.12 x64、Microsoft ODBC Driver 18 和带 `libx264` 的 FFmpeg。将项目放到服务账号可读取的路径，例如 `C:\Apps\hawkeye_scorer_web`。准备独立数据目录和可用中文字体。先安装站点依赖，再根据目标服务器的 NVIDIA 驱动与 CUDA 支持选择 PyTorch。CPU 可用于功能验证。正式计分的延迟取决于硬件和画面，现场测量后再确定运行容量。

- [Microsoft ODBC Driver 下载](https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server)
- [PyTorch Windows 安装命令](https://pytorch.org/get-started/locally/)
- [IIS URL Rewrite 与 ARR 反向代理](https://learn.microsoft.com/en-us/iis/extensions/url-rewrite-module/reverse-proxy-with-url-rewrite-v2-and-application-request-routing)
- [WinSW 发行与使用说明](https://github.com/winsw/winsw)

## SQL Server 和服务账号

在 SQL Server 上为应用创建空数据库，例如 `HawkeyeScorer`。用迁移账号依次执行 `sql/001_initial.sql`、`sql/002_auth.sql`、`sql/003_history.sql` 和 `sql/004_segment_counts.sql`，使用 `sqlcmd` 时追加 `-I`。运行账号需能登录数据库。对独立的 Web 和 Worker SQL 登录分别应用相应授权。采用 SQL 登录时，将凭据置于受限的本机配置文件。生产环境使用与 SQL Server 主机名匹配的受信任证书。

```sql
GRANT SELECT, INSERT, UPDATE, DELETE ON dbo.HawkeyeRuns TO [HawkeyeApp];
GRANT SELECT, INSERT, DELETE ON dbo.HawkeyeLandings TO [HawkeyeApp];
-- 以下权限只授予 Web SQL 登录
GRANT SELECT ON dbo.AuthUsers TO [HawkeyeApp];
GRANT UPDATE ON OBJECT::dbo.AuthUsers (password_hash, must_change, temporary_until) TO [HawkeyeApp];
GRANT SELECT, INSERT, UPDATE ON dbo.AuthSessions TO [HawkeyeApp];
GRANT SELECT, INSERT, UPDATE ON dbo.AuthThrottle TO [HawkeyeApp];
GRANT INSERT ON dbo.AuthAudit TO [HawkeyeApp];
```

按 README 建立虚拟环境和 `deploy/settings.local.ps1`。按角色配置 SQL 连接，限制本地配置与数据目录的访问。为 Web 配置 `HAWKEYE_PUBLIC_ORIGIN`（外部 HTTPS 源，省略路径）与独立的随机 `HAWKEYE_AUTH_CSRF_KEY`，并清理旧 Basic Auth 凭据。先按 README 的账号管理流程建立首个管理员。每天使用独立管理连接运行 `python -m web.accounts cleanup`，清理过期会话、限流窗口和超过 90 天的审计记录。

## 服务与站点

在命令行验证两个角色后，在 `deploy\` 放置同版的两个 WinSW 可执行文件，分别命名为 `HawkeyeWeb.exe` 和 `HawkeyeWorker.exe`。对应 XML 已在目录中。使用管理员 PowerShell 安装这两项服务，在服务属性的“登录”页配置实际的 Windows 服务账号。确认该账号可以执行本地 PowerShell 脚本，再启动服务。

```powershell
.\deploy\HawkeyeWeb.exe install
.\deploy\HawkeyeWorker.exe install
# 在 Windows 服务管理界面设置两项服务的登录账号。
.\deploy\HawkeyeWeb.exe start
.\deploy\HawkeyeWorker.exe start
```

仅部署一个工作进程，两角色使用同一数据目录。IIS 站点的物理目录指向 `deploy\iis`，启用 URL Rewrite 和 ARR 的代理功能，绑定 HTTPS 证书，并保留 IIS 匿名身份验证，将登录交给应用。在 IIS 服务器级 URL Rewrite 的允许服务器变量中加入 `HTTP_X_FORWARDED_PROTO` 和 `HTTP_X_FORWARDED_FOR`，以便本站重写规则覆盖客户端传入的值。站点使用独立主机名的根路径，Uvicorn 仅监听 `127.0.0.1:8016` 并只信任 IIS 回环代理。需要维护时，通过网页停止接收并等待运行进入终态，再重启服务。

## 现场验收

预览由 Web 服务启动 FFmpeg。实时计分 Worker 会读取总览保存的 RTSP 地址。确认两个服务都能读取同一数据目录的 `preview-source.json`，都使用同一允许列表，且 PATH 中包含 FFmpeg。在网络出口仅允许 FFmpeg 连接授权摄像机的 RTSP 地址和端口，包括重定向后的连接。额外机位通过 `HAWKEYE_PREVIEW_RTSP_TARGETS` 配置。

1. 配置 `HAWKEYE_REPLAY_DIR` 为封存 TS 目录。对同一批画面用原版 Demo16 和站点运行一次。比较运动员编号、触地秒数、分数、状态和视频覆盖区间。
2. 删除回放配置后重启两项服务，验证真实 RTSP。记录首条成绩耗时、已接收视频与积压分段，确认停止接收后已接收画面处理完成。
3. 验证两个浏览器同时发起运行时只有一个成功。检查 Excel 下载、MP4 拖动、页面刷新及历史成绩的一致性。
4. 在试运行期间验证断流重连、SQL 短时断开和工作进程重启。已封存成绩应可补录，原运行记为已中断，新的运行可正常开始。
5. 把 SQL Server 和运行文件纳入同一套备份计划，按业务留存周期检查磁盘空间和恢复步骤。
6. 通过 IIS 打开「视频流总览」，确认播放期间画面持续更新。若画面成批刷新，检查 ARR 的代理响应缓冲配置后复测。暂停或切换到计分页后确认 FFmpeg 停止拉流。用另一个浏览器和重启后的 Web 服务验证共享地址。
