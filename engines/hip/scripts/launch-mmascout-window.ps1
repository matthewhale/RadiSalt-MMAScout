param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [string]$ModelName = "mmascout-qwen4",
    [string]$KvDtype = "k8v4",
    [int]$ScoutK = 7,
    [int]$VramCapMib = 0,
    [switch]$DiskTier,
    [int]$MaxModelLen = 65536,
    [int]$Port = 8096,
    [string]$Suite = "",
    [int]$C3Ctx = 32768,
    [string]$BuildDir = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\build"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$logDir   = Join-Path $repoRoot "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }

$stamp   = Get-Date -Format "yyyyMMdd-HHmmss"
$logFile = Join-Path $logDir "mmascout-$ModelName-$stamp.log"
$runner  = Join-Path $logDir "run-$stamp.ps1"

$benchScript = "C:\Projects\Radiance-2.10.1-MMAScout-Windows\scripts\run-mmascout-bench.ps1"

if ($Suite) {
    $diskArg = if ($DiskTier) { "-DiskTier" } else { "" }
    $vramArg = if ($VramCapMib -gt 0) { "-VramCapMib $VramCapMib" } else { "" }
    $cmdBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout-Strix-Halo v0.7.0 | $ModelName | KV=$KvDtype | K=$ScoutK'
Write-Host '======================================================================' -ForegroundColor Cyan
Write-Host '  MMAScout-Strix-Halo v0.7.0 - Live Benchmark Window' -ForegroundColor Cyan
Write-Host '  Log file: $logFile' -ForegroundColor Yellow
Write-Host '  (Window will stay open after exit so you can inspect all results)' -ForegroundColor DarkGray
Write-Host '======================================================================' -ForegroundColor Cyan
& '$benchScript' -ModelPath '$ModelPath' -ModelName '$ModelName' -KvDtype '$KvDtype' -ScoutK $ScoutK $vramArg $diskArg -MaxModelLen $MaxModelLen -Port $Port -Suite '$Suite' -C3Ctx $C3Ctx -BuildDir '$BuildDir' 2>&1 | Tee-Object -FilePath '$logFile'
`$ec = `$LASTEXITCODE
Write-Host ''
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  FINISHED (exit code: `$ec)  |  Full log saved to: $logFile" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
"@
} else {
    $yamlPath = Join-Path $logDir "serve-$ModelName-$stamp.yaml"
    $nSpec = if ($ScoutK -le 1) { 0 } else { $ScoutK }
    $yamlLines = @(
        "server:"
        "  host: 127.0.0.1"
        "  port: $Port"
        "  radiance-home: $($BuildDir -replace '\\','/')/radiance_home"
        "  proceed-with-incompatible-configuration: true"
        "models:"
        "  ${ModelName}:"
        "    model: $($ModelPath -replace '\\','/')"
        "    max-model-len: $MaxModelLen"
        "    max-num-batched-tokens: 4096"
        "    max-num-seqs: 1"
        "    kv-cache-dtype: $KvDtype"
        "    ngram-placement: disk"
        "    num-speculative-tokens: $nSpec"
    )
    if ($VramCapMib -gt 0) { $yamlLines += "    gpu-memory-mib: $VramCapMib" }
    if ($DiskTier)         { $yamlLines += "    weights-disk-tier: true" }
    Set-Content -Path $yamlPath -Value ($yamlLines -join "`r`n") -Encoding UTF8

    $cmdBody = @"
`$Host.UI.RawUI.WindowTitle = 'MMAScout-Strix-Halo v0.7.0 Server | $ModelName | :$Port'
`$env:PATH = '$BuildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\lib\llvm\bin;' + `$env:PATH
`$env:RADIANCE_HOME = '$BuildDir\radiance_home'
Write-Host '======================================================================' -ForegroundColor Cyan
Write-Host '  MMAScout-Strix-Halo v0.7.0 - Standalone Server Window' -ForegroundColor Cyan
Write-Host '  Endpoint: http://127.0.0.1:$Port  |  KV=$KvDtype  |  ScoutK=$ScoutK' -ForegroundColor Green
Write-Host '  Log file: $logFile' -ForegroundColor Yellow
Write-Host '  (Window stays open on exit so output never disappears)' -ForegroundColor DarkGray
Write-Host '======================================================================' -ForegroundColor Cyan
& '$BuildDir\bin\radiance.exe' --config '$yamlPath' 2>&1 | Tee-Object -FilePath '$logFile'
`$ec = `$LASTEXITCODE
Write-Host ''
Write-Host "======================================================================" -ForegroundColor Yellow
Write-Host "  SERVER EXITED (exit code: `$ec)  |  Full log saved to: $logFile" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Yellow
"@
}

Set-Content -Path $runner -Value $cmdBody -Encoding UTF8
Start-Process powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-File", $runner)
Write-Host "Launched standalone visible window!"
Write-Host "  Live log file: $logFile"
