param(
    [string]$ModelPath = "D:\LocalLLM\models\qwen4-35b-a3b\qwen4-35b-a3b-mmascout-df2.rad",
    [string]$ModelName = "mmascout-qwen4-k8v4-k7",
    [string]$KvDtype = "k8v4",
    [int]$ScoutK = 7,
    [int]$MaxModelLen = 131072,
    [int]$Port = 8096,
    [string]$Suite = "aime2026,gpqa",
    [int]$AimeMaxTokens = 120000,
    [int]$GpqaMaxTokens = 32768,
    [int]$GpqaLimit = 50,
    [int]$Seed = 1,
    [string]$BuildDir = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\build"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$logDir   = Join-Path $repoRoot "logs"
$benchDir = Join-Path $repoRoot "benches"
New-Item -ItemType Directory -Path $logDir, $benchDir -Force | Out-Null

$stamp      = Get-Date -Format "yyyyMMdd-HHmmss"
$serverLog  = Join-Path $logDir "intel-server-$ModelName-$stamp.log"
$evalLog    = Join-Path $logDir "intel-eval-$ModelName-$stamp.log"
$serverRun  = Join-Path $logDir "intel-server-$stamp.ps1"
$evalRun    = Join-Path $logDir "intel-eval-$stamp.ps1"
$yamlPath   = Join-Path $logDir "intel-serve-$ModelName-$stamp.yaml"
$py         = "C:\Users\mhale\AppData\Local\Programs\Python\Python312\python.exe"
$nSpec      = if ($ScoutK -le 1) { 0 } else { $ScoutK }

Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

$yaml = @"
server:
  log: info
  host: 127.0.0.1
  port: $Port
  radiance-home: $($BuildDir -replace '\\','/')/radiance_home
  kernels: halo,generic,avx
  proceed-with-incompatible-configuration: true

cards: [0]

memory:
  gpu-headroom-mib: 1024
  host-headroom-mib: 4096

models:
  ${ModelName}:
    model: $($ModelPath -replace '\\','/')
    pin: true
    preload: true
    ngram-placement: disk
    max-model-len: $MaxModelLen
    max-num-batched-tokens: 4096
    max-num-seqs: 1
    kv-cache-dtype: $KvDtype
    num-speculative-tokens: $nSpec
"@
Set-Content -Path $yamlPath -Value $yaml -Encoding UTF8

$serverBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout INTEL SERVER | $ModelName | ctx=$MaxModelLen | KV=$KvDtype | K=$ScoutK'
`$env:PATH = '$BuildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\lib\llvm\bin;' + `$env:PATH
`$env:RADIANCE_HOME = '$BuildDir\radiance_home'
Write-Host '======================================================================' -ForegroundColor Cyan
Write-Host '  MMAScout-Strix-Halo v0.7.0  |  INTELLIGENCE SERVER' -ForegroundColor Cyan
Write-Host '  Endpoint: http://127.0.0.1:$Port' -ForegroundColor Green
Write-Host '  max-model-len: $MaxModelLen   KV: $KvDtype   ScoutK: $ScoutK' -ForegroundColor Green
Write-Host '  AIME max_tokens: $AimeMaxTokens   GPQA max_tokens: $GpqaMaxTokens' -ForegroundColor Green
Write-Host '  Log: $serverLog' -ForegroundColor Yellow
Write-Host '  Window stays open on exit' -ForegroundColor DarkGray
Write-Host '======================================================================' -ForegroundColor Cyan
& '$BuildDir\bin\radiance.exe' --config '$yamlPath' 2>&1 | Tee-Object -FilePath '$serverLog'
Write-Host ''
Write-Host ('SERVER EXITED  |  log: $serverLog') -ForegroundColor Yellow
"@
Set-Content -Path $serverRun -Value $serverBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $serverRun)

$evalBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout INTEL EVAL | AIME 2026 + GPQA-D | $ModelName'
`$env:PYTHONUNBUFFERED = '1'
Write-Host '======================================================================' -ForegroundColor Cyan
Write-Host '  MMAScout-Strix-Halo v0.7.0  |  INTELLIGENCE EVAL' -ForegroundColor Cyan
Write-Host '  Suite: $Suite' -ForegroundColor Green
Write-Host '  AIME 2026: temp=1.0 top_p=0.95 top_k=20 pp=0.0 effort=xhigh max_tokens=$AimeMaxTokens seed=$Seed' -ForegroundColor Green
Write-Host '  GPQA-D:    temp=1.0 top_p=0.95 top_k=20 pp=0.0 effort=xhigh max_tokens=$GpqaMaxTokens limit=$GpqaLimit seed=$Seed' -ForegroundColor Green
Write-Host '  Context window: $MaxModelLen (must exceed prompt + max_tokens)' -ForegroundColor Green
Write-Host '  Log: $evalLog' -ForegroundColor Yellow
Write-Host '  Window stays open on exit' -ForegroundColor DarkGray
Write-Host '======================================================================' -ForegroundColor Cyan
`$ready = `$false
for (`$i = 0; `$i -lt 240; `$i++) {
    try {
        `$r = Invoke-RestMethod 'http://127.0.0.1:$Port/v1/models' -TimeoutSec 2
        if (`$r.data.Count -gt 0) { `$ready = `$true; break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not `$ready) {
    Write-Host 'ERROR: server did not become ready on port $Port' -ForegroundColor Red
    exit 1
}
Write-Host 'Server READY. Starting intelligence suites...' -ForegroundColor Green
& '$py' -u 'C:\Projects\LocalLLM\benches\leaderboard_eval.py' ``
    --port $Port ``
    --engine 'MMAScout-Strix-Halo v0.7.0 (Qwen4-35B-A3B Hybrid + k8v4 + DFlash2 K=$ScoutK)' ``
    --label '$ModelName' ``
    --suite '$Suite' ``
    --effort xhigh ``
    --temp 1.0 ``
    --top-p 0.95 ``
    --top-k 20 ``
    --presence-penalty 0.0 ``
    --seed $Seed ``
    --max-tokens $AimeMaxTokens ``
    --gpqa-max-tokens $GpqaMaxTokens ``
    --gpqa-limit $GpqaLimit ``
    --out-dir '$benchDir' 2>&1 | Tee-Object -FilePath '$evalLog'
`$ec = `$LASTEXITCODE
Write-Host ''
Write-Host ('EVAL FINISHED (exit ' + `$ec + ')  |  log: $evalLog') -ForegroundColor Green
Write-Host ('AIME JSON: $benchDir\lb-aime2026-$ModelName.json') -ForegroundColor Yellow
Write-Host ('GPQA JSON: $benchDir\lb-gpqa-$ModelName.json') -ForegroundColor Yellow
"@
Set-Content -Path $evalRun -Value $evalBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $evalRun)

Write-Host "Launched intelligence windows."
Write-Host "  Server log: $serverLog"
Write-Host "  Eval log:   $evalLog"
Write-Host "  Benches:    $benchDir"
