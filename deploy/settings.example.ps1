# Copy to settings.local.ps1 and set its ACL before adding real credentials.
$env:HAWKEYE_SQL_CONNECTION = 'Driver={ODBC Driver 18 for SQL Server};Server=tcp:sql.example.internal,1433;Database=HawkeyeScorer;Trusted_Connection=yes;Encrypt=yes;TrustServerCertificate=no;'
# Optional when the two roles connect with different SQL settings:
# if ($Role -eq 'Worker') { $env:HAWKEYE_SQL_CONNECTION = 'WORKER_CONNECTION_STRING' }
$env:HAWKEYE_DATA_DIR = 'D:\HawkeyeData'
$env:HAWKEYE_SOURCE_NAME = 'Landing Zone'
$env:HAWKEYE_RTSP_URL = 'rtsp://camera.example.internal:554/live'
$env:HAWKEYE_DEVICE = 'auto'
# $env:HAWKEYE_REVIEW_DEVICE = 'cuda:0'
# $env:HAWKEYE_PROFILE = '1'
# $env:HAWKEYE_REVIEW_SCHP_BATCH = '2'
# $env:HAWKEYE_DRAIN_ON_POSE_DEVICE = '1'
$env:HAWKEYE_PUBLIC_ORIGIN = 'https://hawkeye.example.internal'
# Generate a unique value with the application's Python: python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:HAWKEYE_AUTH_CSRF_KEY = 'SET_A_UNIQUE_RANDOM_VALUE'
# Use a local TS directory instead of RTSP for acceptance.
# $env:HAWKEYE_REPLAY_DIR = 'D:\HawkeyeReplay'
# $env:DEMO13_FONT = 'C:\Windows\Fonts\msyh.ttc'
# $env:Path = 'C:\ffmpeg\bin;' + $env:Path
