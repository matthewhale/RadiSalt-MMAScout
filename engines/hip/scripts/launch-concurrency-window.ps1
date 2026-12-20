param(
    [int]$MaxModelLen = 262144,
    [int]$MaxNumSeqs = 8,
    [int]$ScoutK = 7,
    [int]$Port = 8096
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $repoRoot "logs"
New-Item -ItemType Directory -Path $logDir, (Join-Path $repoRoot "benches") -Force | Out-Null

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$serverLog = Join-Path $logDir "conc-server-$stamp.log"
$evalLog = Join-Path $logDir "conc-eval-$stamp.log"
$yamlPath = Join-Path $logDir "conc-serve-$stamp.yaml"
$serverRun = Join-Path $logDir "conc-server-$stamp.ps1"
$evalRun = Join-Path $logDir "conc-eval-$stamp.ps1"
$buildDir = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\build"
$modelPath = "D:/LocalLLM/models/qwen4-35b-a3b/qwen4-35b-a3b-mmascout-df2.rad"
$nSpec = if ($ScoutK -le 1) { 0 } else { $ScoutK }

Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $PID } | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

$yaml = @"
server:
  log: info
  host: 127.0.0.1
  port: $Port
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
    max-model-len: $MaxModelLen
    max-num-batched-tokens: 4096
    max-num-seqs: $MaxNumSeqs
    kv-cache-dtype: k8v4
    num-speculative-tokens: $nSpec
    prefix-resume: nearest
    prefix-cache-mib: 16384
    prefix-cache-ttl: 0
"@
Set-Content -Path $yamlPath -Value $yaml -Encoding UTF8

$serverBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout CONCURRENCY SERVER | seqs=$MaxNumSeqs | ctx=$MaxModelLen | k8v4 | K=$ScoutK'
`$env:PATH = '$buildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;' + `$env:PATH
`$env:RADIANCE_HOME = '$buildDir\radiance_home'
Write-Host 'MMAScout concurrency server' -ForegroundColor Cyan
Write-Host 'max-num-seqs $MaxNumSeqs   max-model-len $MaxModelLen   prefix-resume nearest   host tier 16384 MiB' -ForegroundColor Green
Write-Host 'Log: $serverLog' -ForegroundColor Yellow
& '$buildDir\bin\radiance.exe' --config '$yamlPath' 2>&1 | Tee-Object -FilePath '$serverLog'
Write-Host 'SERVER EXITED' -ForegroundColor Yellow
"@
Set-Content -Path $serverRun -Value $serverBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $serverRun)

$evalBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout CONCURRENCY EVAL | shared KV + parallel sessions'
`$env:PYTHONUNBUFFERED = '1'
`$env:MMASCOUT_PORT = '$Port'
Write-Host 'Waiting for concurrency server...' -ForegroundColor Cyan
`$ready = `$false
for (`$i = 0; `$i -lt 240; `$i++) {
    try {
        `$r = Invoke-RestMethod 'http://127.0.0.1:$Port/v1/models' -TimeoutSec 2
        if (`$r.data.Count -gt 0) { `$ready = `$true; break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not `$ready) { Write-Host 'SERVER NOT READY' -ForegroundColor Red; exit 1 }
Write-Host 'Server READY. Starting concurrency probe...' -ForegroundColor Green
& 'C:\Users\mhale\AppData\Local\Programs\Python\Python312\python.exe' -u '$repoRoot\scripts\concurrency_eval.py' 2>&1 | Tee-Object -FilePath '$evalLog'
Write-Host 'CONCURRENCY EVAL FINISHED' -ForegroundColor Green
Write-Host 'Log: $evalLog' -ForegroundColor Yellow
"@
Set-Content -Path $evalRun -Value $evalBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $evalRun)

Write-Host "Paused the one-sequence intelligence server."
Write-Host "AIME checkpoint remains at C:\Projects\MMAScout-Strix-Halo\benches\lb-aime2026-mmascout-qwen4-k8v4-k7.json"
Write-Host "Server log: $serverLog"
Write-Host "Eval log:   $evalLog"
