param(
    [int]$MaxModelLen = 262144,
    [int]$MaxNumSeqs = 8,
    [int]$ScoutK = 7,
    [int]$Port = 8096,
    [int]$PrefixCacheMib = 8192
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $repoRoot "logs"
$cacheDir = Join-Path $repoRoot "cache"
New-Item -ItemType Directory -Path $logDir, (Join-Path $repoRoot "benches"), $cacheDir, (Join-Path $cacheDir "swarms") -Force | Out-Null

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$serverLog = Join-Path $logDir "swarm-server-$stamp.log"
$evalLog = Join-Path $logDir "swarm-eval-$stamp.log"
$restoreLog = Join-Path $logDir "swarm-restore-$stamp.log"
$yamlPath = Join-Path $logDir "swarm-serve-$stamp.yaml"
$serverRun = Join-Path $logDir "swarm-server-$stamp.ps1"
$evalRun = Join-Path $logDir "swarm-eval-$stamp.ps1"
$buildDir = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\build"
$modelPath = "D:/LocalLLM/models/qwen4-35b-a3b/qwen4-35b-a3b-mmascout-df2.rad"
$savePath = "C:/Projects/MMAScout-Strix-Halo/cache/swarm-prefix.kv"
$archivePath = "C:\Projects\MMAScout-Strix-Halo\cache\swarms\swarm-080.kv"
$nSpec = if ($ScoutK -le 1) { 0 } else { $ScoutK }

Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $PID } | Stop-Process -Force -ErrorAction SilentlyContinue
Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
if (Test-Path $savePath) { Remove-Item $savePath -Force }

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
    prefix-cache-mib: $PrefixCacheMib
    prefix-cache-ttl: 0
    prefix-cache-save: $savePath
"@
Set-Content -Path $yamlPath -Value $yaml -Encoding UTF8

function Start-SwarmServer([string]$LogPath, [string]$Title) {
    $body = @"
`$Host.UI.RawUI.WindowTitle = '$Title'
`$env:PATH = '$buildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;' + `$env:PATH
`$env:RADIANCE_HOME = '$buildDir\radiance_home'
Write-Host 'MMAScout-Strix-Halo v0.10.0 swarm KV server' -ForegroundColor Cyan
Write-Host 'prefix-resume nearest   prefix-cache-save on   ttl 0   seqs=$MaxNumSeqs   ctx=$MaxModelLen' -ForegroundColor Green
Write-Host 'Log: $LogPath' -ForegroundColor Yellow
& '$buildDir\bin\radiance.exe' --config '$yamlPath' 2>&1 | Tee-Object -FilePath '$LogPath'
Write-Host 'SERVER EXITED' -ForegroundColor Yellow
"@
    Set-Content -Path $serverRun -Value $body -Encoding UTF8
    Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $serverRun)
}

function Wait-SwarmServer {
    for ($i = 0; $i -lt 240; $i++) {
        try {
            $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2
            if ($r.data.Count -gt 0) { return $true }
        } catch {}
        Start-Sleep -Seconds 2
    }
    return $false
}

Start-SwarmServer $serverLog "MMAScout SWARM SERVER | v0.10.0 | seqs=$MaxNumSeqs"

$evalBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout SWARM KV EVAL | v0.10.0 | live share, save, GC'
`$env:PYTHONUNBUFFERED = '1'
`$env:MMASCOUT_PORT = '$Port'
Write-Host 'Waiting for swarm server...' -ForegroundColor Cyan
`$ready = `$false
for (`$i = 0; `$i -lt 240; `$i++) {
    try {
        `$r = Invoke-RestMethod 'http://127.0.0.1:$Port/v1/models' -TimeoutSec 2
        if (`$r.data.Count -gt 0) { `$ready = `$true; break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not `$ready) { Write-Host 'SERVER NOT READY' -ForegroundColor Red; exit 1 }
Write-Host 'Server READY. Starting live swarm KV probe...' -ForegroundColor Green
& 'C:\Users\mhale\AppData\Local\Programs\Python\Python312\python.exe' -u '$repoRoot\scripts\swarm_kv_eval.py' --phase live 2>&1 | Tee-Object -FilePath '$evalLog'
Write-Host 'LIVE SWARM PROBE FINISHED' -ForegroundColor Green
Write-Host 'Log: $evalLog' -ForegroundColor Yellow
"@
Set-Content -Path $evalRun -Value $evalBody -Encoding UTF8
$evalProc = Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $evalRun) -PassThru

Write-Host "MMAScout-Strix-Halo v0.10.0 swarm test started."
Write-Host "Server log: $serverLog"
Write-Host "Eval log:   $evalLog"
Write-Host "Waiting for the live probe to finish before the restore start..."

$deadline = (Get-Date).AddMinutes(20)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $evalLog) -and (Select-String -Path $evalLog -Pattern "wrote " -Quiet)) { break }
    if ($evalProc.HasExited -and -not (Test-Path $evalLog)) { break }
    Start-Sleep -Seconds 2
}
if (-not ((Test-Path $evalLog) -and (Select-String -Path $evalLog -Pattern "wrote " -Quiet))) {
    Write-Host "LIVE PROBE DID NOT FINISH" -ForegroundColor Red
    exit 1
}

Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
if (-not (Test-Path $archivePath)) {
    Write-Host "NO SAVED SWARM ARCHIVE" -ForegroundColor Red
    exit 1
}
Copy-Item $archivePath $savePath -Force
Write-Host "Restored archive onto $savePath"

$restoreServerLog = Join-Path $logDir "swarm-server-restore-$stamp.log"
Start-SwarmServer $restoreServerLog "MMAScout SWARM RESTORE SERVER | v0.10.0"
if (-not (Wait-SwarmServer)) {
    Write-Host "RESTORE SERVER NOT READY" -ForegroundColor Red
    exit 1
}

$restoreRun = Join-Path $logDir "swarm-restore-$stamp.ps1"
$restoreBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout SWARM KV RESTORE | v0.10.0 | previous swarm cache'
`$env:PYTHONUNBUFFERED = '1'
`$env:MMASCOUT_PORT = '$Port'
Write-Host 'Server READY. Probing the restored swarm cache...' -ForegroundColor Green
& 'C:\Users\mhale\AppData\Local\Programs\Python\Python312\python.exe' -u '$repoRoot\scripts\swarm_kv_eval.py' --phase restore 2>&1 | Tee-Object -FilePath '$restoreLog'
Write-Host 'RESTORE PROBE FINISHED' -ForegroundColor Green
Write-Host 'Log: $restoreLog' -ForegroundColor Yellow
"@
Set-Content -Path $restoreRun -Value $restoreBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $restoreRun)
Write-Host "Restore server log: $restoreServerLog"
Write-Host "Restore eval log:   $restoreLog"
