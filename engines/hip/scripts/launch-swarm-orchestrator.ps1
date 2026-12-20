$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $repoRoot "logs"
$cacheDir = Join-Path $repoRoot "cache"
New-Item -ItemType Directory -Path $logDir, (Join-Path $repoRoot "benches"), $cacheDir -Force | Out-Null

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$serverLog = Join-Path $logDir "orch-server-$stamp.log"
$evalLog = Join-Path $logDir "orch-eval-$stamp.log"
$yamlPath = Join-Path $logDir "orch-serve-$stamp.yaml"
$serverRun = Join-Path $logDir "orch-server-$stamp.ps1"
$evalRun = Join-Path $logDir "orch-eval-$stamp.ps1"
$uiRun = Join-Path $logDir "orch-ui-$stamp.ps1"
$sampleRun = Join-Path $logDir "orch-sample-$stamp.ps1"
$buildDir = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\build"
$modelPath = "D:/LocalLLM/models/qwen4-35b-a3b/qwen4-35b-a3b-mmascout-df2.rad"
$savePath = "C:/Projects/MMAScout-Strix-Halo/cache/swarm-prefix.kv"
$port = 8096
$uiPort = 8765
$python = "C:\Users\mhale\AppData\Local\Programs\Python\Python312\python.exe"
$liveFile = Join-Path $cacheDir "orch-live.json"
$resourceFile = Join-Path $cacheDir "orch-resources.json"
$stopFile = Join-Path $cacheDir "orch-resources.stop"

Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
    $_.CommandLine -match 'live_ui\.py|swarm_orchestrator\.py'
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.CommandLine -match 'resource_sampler\.ps1'
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
if (Test-Path $stopFile) { Remove-Item $stopFile -Force }
Start-Sleep -Seconds 2
if (Test-Path $savePath) { Remove-Item $savePath -Force }
if (Test-Path $liveFile) { Remove-Item $liveFile -Force }

$yaml = @"
server:
  log: info
  host: 127.0.0.1
  port: $port
  radiance-home: $($buildDir -replace '\\','/')/radiance_home
  kernels: halo,generic,avx
  proceed-with-incompatible-configuration: true

cards: [0]

memory:
  gpu-headroom-mib: 1024
  host-headroom-mib: 4096

models:
  mmascout-qwen4-k8v4-k7:
    model: $modelPath
    pin: true
    preload: true
    ngram-placement: disk
    max-model-len: 262144
    max-num-batched-tokens: 4096
    max-num-seqs: 8
    kv-cache-dtype: k8v4
    num-speculative-tokens: 7
    prefix-resume: nearest
    prefix-cache-mib: 8192
    prefix-cache-ttl: 0
    prefix-cache-save: $savePath
"@
Set-Content -Path $yamlPath -Value $yaml -Encoding UTF8

$sampleBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout RESOURCE SAMPLER | v0.10.0'
& '$repoRoot\scripts\resource_sampler.ps1' -OutFile '$resourceFile' -StopFile '$stopFile'
"@
Set-Content -Path $sampleRun -Value $sampleBody -Encoding UTF8
$sampleProc = Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $sampleRun) -PassThru -WindowStyle Minimized

$uiBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout LIVE UI | v0.10.0'
`$env:PYTHONUNBUFFERED = '1'
`$env:MMASCOUT_PORT = '$port'
`$env:MMASCOUT_UI_PORT = '$uiPort'
Write-Host 'MMAScout live dashboard http://127.0.0.1:$uiPort/' -ForegroundColor Cyan
& '$python' -u '$repoRoot\scripts\live_ui.py'
"@
Set-Content -Path $uiRun -Value $uiBody -Encoding UTF8
$uiProc = Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $uiRun) -PassThru

$serverBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout SWARM SERVER | v0.10.0 | orchestrator'
`$env:PATH = '$buildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;' + `$env:PATH
`$env:RADIANCE_HOME = '$buildDir\radiance_home'
Write-Host 'MMAScout-Strix-Halo v0.10.0 swarm server' -ForegroundColor Cyan
Write-Host 'Log: $serverLog' -ForegroundColor Yellow
& '$buildDir\bin\radiance.exe' --config '$yamlPath' 2>&1 | Tee-Object -FilePath '$serverLog'
Write-Host 'SERVER EXITED' -ForegroundColor Yellow
"@
Set-Content -Path $serverRun -Value $serverBody -Encoding UTF8
$serverProc = Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $serverRun) -PassThru

$evalBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout SWARM ORCHESTRATOR | v0.10.0 | more swarm tests'
`$env:PYTHONUNBUFFERED = '1'
`$env:MMASCOUT_PORT = '$port'
`$env:MMASCOUT_LIVE_FILE = '$liveFile'
`$env:MMASCOUT_RESOURCE_FILE = '$resourceFile'
Write-Host 'MMAScout-Strix-Halo v0.10.0 swarm orchestrator' -ForegroundColor Cyan
Write-Host 'Waiting for swarm server...' -ForegroundColor Cyan
`$ready = `$false
for (`$i = 0; `$i -lt 240; `$i++) {
    try {
        `$r = Invoke-RestMethod 'http://127.0.0.1:$port/v1/models' -TimeoutSec 2
        if (`$r.data.Count -gt 0) { `$ready = `$true; break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not `$ready) { Write-Host 'SERVER NOT READY' -ForegroundColor Red; exit 1 }
Write-Host 'Server READY. Starting orchestrator...' -ForegroundColor Green
& '$python' -u '$repoRoot\scripts\swarm_orchestrator.py' 2>&1 | Tee-Object -FilePath '$evalLog'
Write-Host 'ORCHESTRATOR FINISHED' -ForegroundColor Green
Write-Host 'Log: $evalLog' -ForegroundColor Yellow
"@
Set-Content -Path $evalRun -Value $evalBody -Encoding UTF8
$evalProc = Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $evalRun) -PassThru

$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
Start-Process $edge -ArgumentList @("--new-window", "http://127.0.0.1:$uiPort/")

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class SwarmWin {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
}
"@
Start-Sleep -Seconds 2
$evalProc.Refresh()
if ($evalProc.MainWindowHandle -ne [IntPtr]::Zero) {
    [void][SwarmWin]::ShowWindow($evalProc.MainWindowHandle, 9)
    [void][SwarmWin]::SetForegroundWindow($evalProc.MainWindowHandle)
}

Write-Host "Live UI: http://127.0.0.1:$uiPort/"
Write-Host "Orchestrator window: MMAScout SWARM ORCHESTRATOR | v0.10.0 | more swarm tests"
Write-Host "Server window: MMAScout SWARM SERVER | v0.10.0 | orchestrator"
Write-Host "Server log: $serverLog"
Write-Host "Eval log:   $evalLog"
Write-Host "SERVER_PID=$($serverProc.Id)"
Write-Host "EVAL_PID=$($evalProc.Id)"
Write-Host "UI_PID=$($uiProc.Id)"
Write-Host "SAMPLE_PID=$($sampleProc.Id)"
