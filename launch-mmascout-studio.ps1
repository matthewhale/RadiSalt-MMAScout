$ErrorActionPreference = "Stop"
# MMAScout Unified Studio Launcher (v0.1.3) - Zero Git & Zero Python Pre-Install Required
# Works on ANY Windows PC (GTX 1080, RTX 2080 Ti, RTX 3080 Ti, RTX 50-series, CPU-only).
# Usage:
#   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/launch-mmascout-studio.ps1 | iex

$StudioDir = if ($env:MMASCOUT_STUDIO_DIR) { $env:MMASCOUT_STUDIO_DIR } else { "$env:USERPROFILE\MMAScout-Studio" }
$Port      = if ($env:MMASCOUT_STUDIO_PORT) { [int]$env:MMASCOUT_STUDIO_PORT } else { 8088 }

Write-Host "`n=== MMAScout Unified Studio v0.1.3 ===" -ForegroundColor Cyan
Write-Host "Studio Dir : $StudioDir"
Write-Host "Studio UI  : http://127.0.0.1:$Port/studio`n"

New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "tools") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "models") | Out-Null

# 1. Fetch latest Studio scripts & preset catalog directly from GitHub (no Git needed, cache-busted)
$cb = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$BaseRaw = "https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main"
$Files = @(
    @{ Remote = "$BaseRaw/tools/mmascout_pack.py?t=$cb";        Local = Join-Path $StudioDir "tools\mmascout_pack.py" },
    @{ Remote = "$BaseRaw/tools/mmascout_studio.py?t=$cb";      Local = Join-Path $StudioDir "tools\mmascout_studio.py" },
    @{ Remote = "$BaseRaw/models/bookend_presets.json?t=$cb";   Local = Join-Path $StudioDir "models\bookend_presets.json" }
)
Write-Host "[1/2] Updating MMAScout Studio & preset catalog..." -ForegroundColor Yellow
foreach ($f in $Files) {
    Invoke-WebRequest -UseBasicParsing -Uri $f.Remote -OutFile $f.Local
}

# Stop any previous MMAScout Studio instance listening on $Port so the updated UI binds cleanly
try {
    $old = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($old -and $old.OwningProcess) {
        Write-Host "  Stopping previous Studio instance (PID $($old.OwningProcess)) on port $Port..." -ForegroundColor DarkYellow
        Stop-Process -Id $old.OwningProcess -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
    }
} catch {}

# 2. Locate Python (or auto-download official 11 MB Python 3.12 embeddable zip if missing)
$PyExe = $null
$EmbedPy = Join-Path $StudioDir "python\python.exe"
if (Test-Path $EmbedPy) {
    $PyExe = $EmbedPy
} elseif (Get-Command "python" -ErrorAction SilentlyContinue) {
    $cand = (Get-Command "python").Source
    if ($cand -notlike "*WindowsApps*") { $PyExe = $cand }
}

if (-not $PyExe) {
    Write-Host "[2/2] Python not found - downloading official Python 3.12 embeddable (~11 MB, no admin needed)..." -ForegroundColor Yellow
    $pyDir = Join-Path $StudioDir "python"
    $pyZip = Join-Path $env:TEMP "python-3.12.8-embed-amd64.zip"
    New-Item -ItemType Directory -Force -Path $pyDir | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip" -OutFile $pyZip
    Expand-Archive -Path $pyZip -DestinationPath $pyDir -Force
    Remove-Item $pyZip -Force -ErrorAction SilentlyContinue
    $PyExe = $EmbedPy
} else {
    Write-Host "[2/3] Using Python: $PyExe" -ForegroundColor Green
}

# 3. Auto-install llama-server.exe CUDA (12.4 for Pascal/Turing/Ampere/Ada, 13.5 for Blackwell) if missing
$LlamaExe = Join-Path $StudioDir "bin\llama-server.exe"
if (-not (Test-Path $LlamaExe) -and -not (Get-Command "llama-server.exe" -ErrorAction SilentlyContinue)) {
    Write-Host "[3/3] Installing llama-server.exe CUDA engine into $StudioDir\bin ..." -ForegroundColor Yellow
    try {
        & $PyExe -c "import sys; sys.path.insert(0, r'$StudioDir\tools'); import mmascout_studio as s; p = s._install_llama_server_win(); print('Ready:', p)"
    } catch {
        Write-Host "  (Skipped auto-install of llama-server; Studio will retry on first Serve click)" -ForegroundColor DarkYellow
    }
} else {
    Write-Host "[3/3] llama-server.exe ready." -ForegroundColor Green
}

Write-Host "`nLaunching MMAScout Studio at http://127.0.0.1:$Port/studio (press Ctrl+C to stop)..." -ForegroundColor Green
& $PyExe (Join-Path $StudioDir "tools\mmascout_studio.py") --port $Port --open
