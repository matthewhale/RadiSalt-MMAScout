$ErrorActionPreference = "Stop"
# MMAScout Unified Studio Launcher (v0.2.0) - Zero Git & Zero Python Pre-Install Required
# Works on ANY Windows PC (GTX 1080 Ti, RTX 2080 Ti, RTX 3060 Ti, RTX 3080 Ti, RTX 50-series, CPU-only).
# Usage:
#   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/launch-mmascout-studio.ps1 | iex

$StudioDir = if ($env:MMASCOUT_STUDIO_DIR) { $env:MMASCOUT_STUDIO_DIR } else { "$env:USERPROFILE\MMAScout-Studio" }
$Port      = if ($env:MMASCOUT_STUDIO_PORT) { [int]$env:MMASCOUT_STUDIO_PORT } else { 8089 }

Write-Host "`n=== MMAScout Studio v0.2.0 ===" -ForegroundColor Cyan
Write-Host "Studio Dir : $StudioDir"
Write-Host "Desktop UI : http://127.0.0.1:$Port/desktop"
Write-Host "Studio UI  : http://127.0.0.1:$Port/studio"
Write-Host "Engine UI  : http://127.0.0.1:$Port/engine/`n"

Write-Warning "USE AT YOUR OWN RISK. This software is hard on hardware and can reduce its lifespan, similar to cryptocurrency mining. The authors are not liable for damage to equipment."
Write-Host "Full disclaimer: https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/DISCLAIMER.md`n"

New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "tools") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "models") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "web\fonts") | Out-Null

# 1. Fetch latest Studio scripts, preset catalog & Basalt Engine UI web assets (no Git needed, cache-busted)
$cb = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$BaseRaw = "https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main"
$Files = @(
    @{ Remote = "$BaseRaw/tools/mmascout_pack.py?t=$cb";        Local = Join-Path $StudioDir "tools\mmascout_pack.py" },
    @{ Remote = "$BaseRaw/tools/mmascout_studio.py?t=$cb";      Local = Join-Path $StudioDir "tools\mmascout_studio.py" },
    @{ Remote = "$BaseRaw/models/bookend_presets.json?t=$cb";   Local = Join-Path $StudioDir "models\bookend_presets.json" }
)
Write-Host "[1/3] Updating MMAScout Studio v0.2.0 & preset catalog..." -ForegroundColor Yellow
foreach ($f in $Files) {
    Invoke-WebRequest -UseBasicParsing -Uri $f.Remote -OutFile $f.Local
}

# Sync Basalt graphical Engine UI assets into $StudioDir\web (only fetches missing files or index.html/app.js)
$WebDir = Join-Path $StudioDir "web"
$WebAssets = @(
    "index.html","app.css","app.js","topbar.js","chat.js","bench.js","monitor.js","logs.js","shell.js",
    "console-kit.js","console-panes.js","lock.js","marked.js","share.js","i18n.js","i18n-en.js",
    "i18n-ar.js","i18n-es.js","i18n-fr.js","i18n-it.js","i18n-ko.js","i18n-ru.js","i18n-tr.js","i18n-zh.js",
    "favicon.svg","favicon-32.png","apple-touch-icon.png","mark.svg","salty.png",
    "salty-card-focus.webp","salty-card-hex.webp","salty-card-orbs.webp","salty-card-overcharge.webp","salty-card-rune.webp","salty-card-wave.webp",
    "fonts/geist-latin-wght.woff2","fonts/geist-mono-latin-wght.woff2"
)
if (-not (Test-Path (Join-Path $WebDir "app.js"))) {
    Write-Host "  Syncing MMAScout Engine graphical UI assets..." -ForegroundColor Yellow
}
foreach ($asset in $WebAssets) {
    $dst = Join-Path $WebDir ($asset -replace "/", "\")
    if (-not (Test-Path $dst) -or $asset -in @("index.html","app.css","app.js","topbar.js","chat.js","shell.js","share.js","i18n-en.js")) {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$BaseRaw/engines/cuda/serve/web/$asset?t=$cb" -OutFile $dst
        } catch {}
    }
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

# 3. Auto-install MMAScout-Nvidia.exe (unified .basalt & .gguf CUDA engine) if missing on NVIDIA
$EngineExe = Join-Path $StudioDir "bin\MMAScout-Nvidia.exe"
$HasNvidia = $null -ne (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)
if ($HasNvidia -and -not (Test-Path $EngineExe) -and -not (Get-Command "MMAScout-Nvidia.exe" -ErrorAction SilentlyContinue)) {
    Write-Host "[3/3] Installing MMAScout-Nvidia.exe (unified .basalt & .gguf engine) into $StudioDir\bin ..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path (Join-Path $StudioDir "bin") | Out-Null
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/matthewhale/RadiSalt-MMAScout/releases/latest/download/MMAScout-Nvidia.exe" -OutFile $EngineExe
        Write-Host "  Ready: $EngineExe" -ForegroundColor Green
    } catch {
        Write-Host "  (Could not auto-download MMAScout-Nvidia.exe yet; Studio will check local paths on Serve)" -ForegroundColor DarkYellow
    }
} else {
    Write-Host "[3/3] MMAScout Engine ready." -ForegroundColor Green
}

Write-Host "`nLaunching MMAScout Desktop at http://127.0.0.1:$Port/desktop (press Ctrl+C to stop)..." -ForegroundColor Green
& $PyExe (Join-Path $StudioDir "tools\mmascout_studio.py") --port $Port --desktop
