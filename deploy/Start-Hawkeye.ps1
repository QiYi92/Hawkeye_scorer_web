param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Web','Worker')]
    [string]$Role
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location $project
$config = Join-Path $PSScriptRoot 'settings.local.ps1'
if (-not (Test-Path $config -PathType Leaf)) { throw 'Missing deploy/settings.local.ps1' }
. $config

if (-not $env:HAWKEYE_SQL_CONNECTION -or -not $env:HAWKEYE_DATA_DIR) {
    throw 'Set HAWKEYE_SQL_CONNECTION and HAWKEYE_DATA_DIR.'
}
$env:PYTHONUTF8 = '1'
$python = Join-Path $project '.venv\Scripts\python.exe'
if ($Role -eq 'Web') {
    if (-not $env:HAWKEYE_PUBLIC_ORIGIN -or -not $env:HAWKEYE_AUTH_CSRF_KEY -or $env:HAWKEYE_INSECURE_LOCAL_AUTH -eq '1') {
        throw 'Configure the HTTPS public origin and CSRF key for the Web role.'
    }
    & $python -m uvicorn web.app:app --host 127.0.0.1 --port 8016 --workers 1 --proxy-headers --forwarded-allow-ips 127.0.0.1 --timeout-graceful-shutdown 5
} else {
    & $python -m web.worker
}
exit $LASTEXITCODE
