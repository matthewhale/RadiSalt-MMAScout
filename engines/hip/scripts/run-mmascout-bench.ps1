param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [string]$ModelName = "qwen4-test",
    [string]$KvDtype = "bf16",
    [int]$ScoutK = -1,
    [int]$VramCapMib = 0,
    [switch]$DiskTier,
    [int]$MaxModelLen = 65536,
    [int]$Port = 8096,
    [string]$Suite = "canary",
    [string]$C1Ref = "",
    [int]$C3Ctx = 8192,
    [string]$JsonOut = "",
    [string]$BuildDir = ""
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = "$repo\build" }
$env:PATH = "$BuildDir\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\bin;C:\Projects\LocalLLM\toolchains\therock-10.1\lib\llvm\bin;$env:PATH"
$env:RADIANCE_HOME = "$BuildDir\radiance_home"

$yamlPath = "$env:TEMP\rad-mmascout-$Port.yaml"
$outLog   = "$env:TEMP\rad-mmascout-$Port.out.log"
$errLog   = "$env:TEMP\rad-mmascout-$Port.err.log"

$extraModel = ""
if ($ScoutK -ge 0) {
    $nspec = if ($ScoutK -le 1) { 0 } else { $ScoutK }
    $extraModel += "    num-speculative-tokens: $nspec`n"
}
if ($DiskTier) {
    $extraModel += "    weights-disk-tier: true`n"
}

$memBlock = "memory:`n  gpu-headroom-mib: 1024`n  host-headroom-mib: 4096`n"
if ($VramCapMib -gt 0) {
    $extraModel += "    gpu-memory-mib: $VramCapMib`n"
    $memBlock = "memory:`n  host-headroom-mib: 4096`n"
}

$yaml = @"
server:
  log: info
  host: 127.0.0.1
  port: $Port
  radiance-home: $BuildDir\radiance_home
  kernels: halo,generic,avx
  proceed-with-incompatible-configuration: true

cards: [0]

$memBlock
models:
  ${ModelName}:
    model: $ModelPath
    pin: true
    preload: true
    ngram-placement: disk
    max-model-len: $MaxModelLen
    max-num-batched-tokens: 4096
    max-num-seqs: 1
    kv-cache-dtype: $KvDtype
$extraModel
"@
Set-Content -Path $yamlPath -Value $yaml -Encoding UTF8

    # Kill any stale server on this port
Get-Process radiance -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

Write-Host "================================================================"
Write-Host "[RADIANCE] Starting $ModelName | KV=$KvDtype | ScoutK=$ScoutK | VramCap=${VramCapMib}MiB | DiskTier=$DiskTier"
Write-Host "           Model: $ModelPath"
Write-Host "================================================================"

$proc = Start-Process -FilePath "$BuildDir\bin\radiance.exe" -ArgumentList "--config", $yamlPath -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
try {
    # Wait for server ready or early crash, streaming key startup lines
    $ready = $false
    $deadline = (Get-Date).AddSeconds(180)
    $shownLines = 0
    while ((Get-Date) -lt $deadline) {
        if (Test-Path $errLog) {
            $lines = @(Get-Content $errLog -ErrorAction SilentlyContinue)
            if ($lines.Count -gt $shownLines) {
                for ($i = $shownLines; $i -lt $lines.Count; $i++) {
                    $ln = $lines[$i]
                    if ($ln -match "^E |VRAM|vram|kv:|model:|loaded|listening|gfx1151|draft|speculat|file tier|directio|scout") {
                        Write-Host "  [srv] $ln"
                    }
                }
                $shownLines = $lines.Count
            }
        }
        if ($proc.HasExited) {
            Write-Host "[ERROR] radiance.exe exited early with code $($proc.ExitCode)!"
            Get-Content $errLog -Tail 30 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
            exit 1
        }
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2 -ErrorAction Stop
            if ($resp.data.Count -gt 0) { $ready = $true; break }
        } catch {}
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        Write-Host "[ERROR] Timed out waiting for radiance.exe on port $Port"
        exit 1
    }

    $pyArgs = @("-u", "$repo\scripts\mmascout_eval.py", "--url", "http://127.0.0.1:$Port", "--suite", $Suite, "--c3-ctx", "$C3Ctx")
    if ($C1Ref)   { $pyArgs += @("--c1-ref", $C1Ref) }
    if ($JsonOut) { $pyArgs += @("--json-out", $JsonOut) }
    & python @pyArgs
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        Write-Host "--- STDERR TAIL ---"
        Get-Content $errLog -Tail 30 -ErrorAction SilentlyContinue
    }
    exit $rc
} finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 500
}
