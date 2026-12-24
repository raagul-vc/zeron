<#
.SYNOPSIS
  One-command local deployment: fine-tuned model server (GPU) + ZERON API + War-Room UI.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1
  powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1 -NoModel      # offline engine only
  powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1 -Stop         # stop both servers
#>
param(
    [int]$ApiPort = 8000,
    [int]$ModelPort = 8001,
    [ValidateSet('4bit', 'fp16')][string]$Precision = '4bit',
    [switch]$NoModel,
    [switch]$NoBrowser,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root 'data\logs'
$PidFile = Join-Path $LogDir 'zeron_pids.json'
New-Item -ItemType Directory -Force $LogDir | Out-Null

function Stop-Zeron {
    if (Test-Path $PidFile) {
        $pids = Get-Content $PidFile -Raw | ConvertFrom-Json
        foreach ($name in 'api', 'model') {
            $procId = $pids.$name
            if ($procId) {
                try { Stop-Process -Id $procId -Force -ErrorAction Stop; Write-Host "Stopped $name (pid $procId)" } catch {}
            }
        }
        Remove-Item $PidFile -Force
    } else {
        Write-Host 'No running ZERON processes recorded.'
    }
}

function Wait-Http([string]$Url, [int]$TimeoutSec, [string]$Label) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { Write-Host "  $Label ready ($Url)" -ForegroundColor Green; return $true }
        } catch {}
        Start-Sleep -Seconds 2
    }
    Write-Host "  $Label did not become ready within $TimeoutSec s" -ForegroundColor Red
    return $false
}

if ($Stop) { Stop-Zeron; exit 0 }
if (Test-Path $PidFile) { Write-Host 'Stopping previous ZERON run...'; Stop-Zeron }

$ApiPython = Join-Path $Root '.venv\Scripts\python.exe'
$TrainPython = Join-Path $Root '.venv-train\Scripts\python.exe'
$Adapter = Join-Path $Root 'training\outputs\zeron-sre-lora'
if (-not (Test-Path $ApiPython)) { throw "Missing $ApiPython. Run: python -m venv .venv; .venv\Scripts\pip install -r backend\requirements.txt" }

$pids = @{}
$useModel = (-not $NoModel) -and (Test-Path $TrainPython) -and (Test-Path (Join-Path $Adapter 'adapter_config.json'))
if ((-not $NoModel) -and (-not $useModel)) {
    Write-Host 'Fine-tuned adapter or .venv-train not found -> starting with the deterministic offline engine.' -ForegroundColor Yellow
}

if ($useModel) {
    Write-Host "[1/3] Starting fine-tuned model server on :$ModelPort ($Precision)..." -ForegroundColor Cyan
    $m = Start-Process -FilePath $TrainPython -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -ArgumentList @('scripts\serve_local_model.py', '--port', "$ModelPort", '--precision', $Precision) `
        -RedirectStandardOutput (Join-Path $LogDir 'model_server.log') -RedirectStandardError (Join-Path $LogDir 'model_server.err.log')
    $pids.model = $m.Id
    if (-not (Wait-Http "http://127.0.0.1:$ModelPort/health" 240 'Model server')) {
        Write-Host "  See data\logs\model_server.err.log" -ForegroundColor Yellow
    }
    $env:LOCAL_LLM_BASE_URL = "http://127.0.0.1:$ModelPort/v1"
} else {
    $env:LOCAL_LLM_BASE_URL = ''
}

$Dist = Join-Path $Root 'frontend\dist\index.html'
if (-not (Test-Path $Dist)) {
    Write-Host '[2/3] Building War-Room UI...' -ForegroundColor Cyan
    Push-Location (Join-Path $Root 'frontend')
    if (-not (Test-Path 'node_modules')) { npm ci }
    npm run build
    Pop-Location
} else {
    Write-Host '[2/3] War-Room UI already built (frontend\dist).' -ForegroundColor Cyan
}

Write-Host "[3/3] Starting ZERON API + UI on :$ApiPort..." -ForegroundColor Cyan
$a = Start-Process -FilePath $ApiPython -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
    -ArgumentList @('-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', "$ApiPort") `
    -RedirectStandardOutput (Join-Path $LogDir 'api.log') -RedirectStandardError (Join-Path $LogDir 'api.err.log')
$pids.api = $a.Id
$pids | ConvertTo-Json | Set-Content -Encoding utf8 $PidFile
$null = Wait-Http "http://127.0.0.1:$ApiPort/api/health" 60 'ZERON API'

try {
    $h = Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/health"
    Write-Host ''
    Write-Host "ZERON is live:   http://127.0.0.1:$ApiPort" -ForegroundColor Green
    Write-Host "Swagger docs:    http://127.0.0.1:$ApiPort/docs"
    Write-Host "LLM mode:        $($h.llm_mode)"
    Write-Host "Logs:            data\logs\   |   Stop: scripts\start_zeron.ps1 -Stop"
} catch {}
if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$ApiPort" }
