$ErrorActionPreference = "Stop"
# RadiSalt-MMAScout One-Click Windows Installer and Hugging Face Model Downloader
# Usage (1-liner in PowerShell):
#   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/install-radisalt.ps1 | iex
# Optional overrides via environment variables:
#   $env:RADISALT_DIR    = "D:\RadiSalt-MMAScout"
#   $env:RADISALT_MODELS = "D:\RadiSalt-Models"
#   $env:RADISALT_PORT   = "8081"

$InstallDir = if ($env:RADISALT_DIR)    { $env:RADISALT_DIR }    else { "$env:USERPROFILE\RadiSalt-MMAScout" }
$ModelsDir  = if ($env:RADISALT_MODELS) { $env:RADISALT_MODELS } else { "$env:USERPROFILE\RadiSalt-Models" }
$Port       = if ($env:RADISALT_PORT)   { [int]$env:RADISALT_PORT } else { 8081 }

Write-Host "`n=== RadiSalt-MMAScout Engine Installer v0.1.3 ===" -ForegroundColor Cyan
Write-Host "Install Dir : $InstallDir"
Write-Host "Models Dir  : $ModelsDir"
Write-Host "Server Port : $Port`n"

Write-Warning "USE AT YOUR OWN RISK. This software is hard on hardware and can reduce its lifespan, similar to cryptocurrency mining. The authors are not liable for damage to equipment."
Write-Host "Full disclaimer: https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/DISCLAIMER.md`n"

# 0. Early GPU architecture check (basalt.exe serving requires Blackwell sm_120 / compute_cap >= 12.0)
if (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue) {
    $gpuLines = & nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null
    if ($gpuLines) {
        $hasBlackwell = $false
        foreach ($line in $gpuLines) {
            $parts = $line -split ","
            $gName = $parts[0].Trim()
            $gCap  = $parts[1].Trim()
            Write-Host "Detected GPU : $gName (compute capability $gCap)" -ForegroundColor DarkGray
            $capNum = 0.0
            if ([double]::TryParse($gCap, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$capNum)) {
                if ($capNum -ge 12.0) { $hasBlackwell = $true }
            }
        }
        if (-not $hasBlackwell) {
            Write-Host ""
            Write-Warning "No NVIDIA Blackwell GPU (compute capability 12.0+ / RTX 50-series) was detected."
            Write-Host "  - The Basalt CUDA serving engine (basalt.exe) requires Blackwell (sm_120) + CUDA 13 and will refuse to serve on older GPUs (e.g. GTX 1080 Ti 6.1 / RTX 3060 8.6)." -ForegroundColor Yellow
            Write-Host "  - For GTX 1080 Ti (sm_61) or RTX 3060 (sm_86), this repo currently provides standalone kernel & Shared-KV benchmarks under packages\pascal-1080ti\ and packages\ampere-3060\ (not a .basalt HTTP server)." -ForegroundColor Yellow
            Write-Host ""
            $cont = Read-Host "Continue anyway (e.g. to clone the repo or download AMD .rad files)? (y/N)"
            if ($cont -ne "y" -and $cont -ne "Y") {
                Write-Host "Aborted before downloading engine or models." -ForegroundColor Cyan
                exit 0
            }
        }
    }
}

# 1. Check prerequisites (git is optional - falls back to GitHub zip download)
$hasGit = [bool](Get-Command "git" -ErrorAction SilentlyContinue)

# 2. Clone or download RadiSalt-MMAScout (works with or without git)
if ($hasGit -and (Test-Path (Join-Path $InstallDir ".git"))) {
    Write-Host "[1/4] Updating existing RadiSalt-MMAScout repo..." -ForegroundColor Yellow
    git -C $InstallDir pull --ff-only
} elseif ($hasGit -and -not (Test-Path (Join-Path $InstallDir "engines"))) {
    Write-Host "[1/4] Cloning RadiSalt-MMAScout from GitHub..." -ForegroundColor Yellow
    git clone https://github.com/matthewhale/RadiSalt-MMAScout.git $InstallDir
} else {
    Write-Host "[1/4] Downloading RadiSalt-MMAScout archive from GitHub (no git required)..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $repoZip = Join-Path $env:TEMP "RadiSalt-MMAScout-main.zip"
    $repoTmp = Join-Path $env:TEMP "RadiSalt-MMAScout-extract"
    if (Test-Path $repoTmp) { Remove-Item $repoTmp -Recurse -Force }
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/matthewhale/RadiSalt-MMAScout/archive/refs/heads/main.zip" -OutFile $repoZip
    Expand-Archive -Path $repoZip -DestinationPath $repoTmp -Force
    $inner = Join-Path $repoTmp "RadiSalt-MMAScout-main"
    Copy-Item -Path (Join-Path $inner "*") -Destination $InstallDir -Recurse -Force
    Remove-Item $repoZip -Force -ErrorAction SilentlyContinue
    Remove-Item $repoTmp -Recurse -Force -ErrorAction SilentlyContinue
}

# 3. Download latest Windows x64 Basalt CUDA engine release
$EngineRoot = Join-Path $InstallDir "engine-bin"
New-Item -ItemType Directory -Force -Path $EngineRoot | Out-Null
$BasaltExe = Get-ChildItem -Path $EngineRoot -Filter "basalt.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1

if (-not $BasaltExe) {
    Write-Host "[2/4] Fetching latest Windows x64 Basalt CUDA release..." -ForegroundColor Yellow
    $release = Invoke-RestMethod "https://api.github.com/repos/jesdga95/basalt/releases/latest"
    $asset = $release.assets | Where-Object { $_.name -like "*windows-x64.zip" } | Select-Object -First 1
    if (-not $asset) { throw "Could not find windows-x64.zip in latest Basalt release." }

    $zipPath = Join-Path $EngineRoot $asset.name
    Write-Host "  Downloading $($asset.name) ($($release.tag_name))..."
    curl.exe -L --progress-bar -o $zipPath $asset.browser_download_url
    Expand-Archive -Path $zipPath -DestinationPath $EngineRoot -Force
    Remove-Item $zipPath -Force
    $BasaltExe = Get-ChildItem -Path $EngineRoot -Filter "basalt.exe" -Recurse | Select-Object -First 1
} else {
    Write-Host "[2/4] Found existing basalt.exe: $($BasaltExe.FullName)" -ForegroundColor Green
}

# Pick Python (prefer bundled basalt .venv if present, else system python)
$VenvPy = Get-ChildItem -Path $EngineRoot -Filter "python.exe" -Recurse -ErrorAction SilentlyContinue |
          Where-Object { $_.FullName -like "*\.venv\Scripts\python.exe" } | Select-Object -First 1
$PythonExe = if ($VenvPy) { $VenvPy.FullName } else { (Get-Command python).Source }
Write-Host "  Using Python: $PythonExe" -ForegroundColor DarkGray

if (-not $VenvPy) {
    Write-Host "  Installing RadiSalt serve dependencies..." -ForegroundColor DarkGray
    & $PythonExe -m pip install --quiet --upgrade fastapi uvicorn httpx pydantic jinja2
}

# 4. Published model catalog from https://huggingface.co/FlopSterStudios/RadiSalt-MMAScout
$HFRepo = "FlopSterStudios/RadiSalt-MMAScout"
$Catalog = @(
    @{ Id = 1; Name = "Qwen4-35B-A3B NVFP4 + 2L MXFP8 (Recommended - 16GB VRAM, 98.98% LQG)"; Size = "35.19 GiB"; Alias = "qwen4-35b-a3b-nvfp4-mx8-mmascout"; Ctx = 262144; Slots = 4; Kv = "nvfp4"; Path = "nvidia/qwen4-35b-a3b-nvfp4-mx8/Qwen4-35B-A3B-NVFP4-MX8-MMAScout.basalt" },
    @{ Id = 2; Name = "Qwen4-35B-A3B NVFP4 (Fastest - 16GB VRAM, 29/30 AIME 2026)";            Size = "32.02 GiB"; Alias = "qwen4-35b-a3b-nvfp4-mmascout";     Ctx = 262144; Slots = 4; Kv = "nvfp4"; Path = "nvidia/qwen4-35b-a3b-nvfp4/Qwen4-35B-A3B-NVFP4-MMAScout.basalt" },
    @{ Id = 3; Name = "Inkling-2-Mini NVFP4 + MXFP8";                                          Size = "18.26 GiB"; Alias = "inkling-2-mini-nvfp4-mx8";          Ctx = 131072; Slots = 4; Kv = "int8";  Path = "nvidia/inkling-2-mini-nvfp4-mx8/Inkling-2-Mini-NVFP4-MX8.basalt" },
    @{ Id = 4; Name = "Inkling-2-Mini Unbound v3.1 NVFP4 + Q8";                                Size = "18.38 GiB"; Alias = "inkling-2-mini-unbound-v3.1";       Ctx = 131072; Slots = 4; Kv = "int8";  Path = "nvidia/inkling-2-mini-unbound-v3.1-nvfp4-q8/Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt" },
    @{ Id = 5; Name = "DeepSeek-V4.1-Flash-1214 (Part 1 of 2 - 3-tier NVMe streaming)";        Size = "268.96 GiB"; Alias = "deepseek-v4.1-flash-1214";         Ctx = 65536;  Slots = 1; Kv = "fp8";   Path = "nvidia/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-MMAScout-01.basalt" },
    @{ Id = 6; Name = "DeepSeek-V4.1-Flash-1214 (Part 2 of 2)";                                Size = "206.71 GiB"; Alias = "deepseek-v4.1-flash-1214-p2";      Ctx = 65536;  Slots = 1; Kv = "fp8";   Path = "nvidia/deepseek-v4.1-flash-1214/DeepSeek-V4.1-Flash-1214-MMAScout-02.basalt" },
    @{ Id = 7; Name = "[AMD Strix Halo .rad] Qwen4-35B-A3B DF2 Hybrid (14/14 AIME 2026)";      Size = "39.58 GiB"; Alias = "amd-qwen4-df2";                    Ctx = 262144; Slots = 4; Kv = "k8v4";  Path = "amd/qwen4-35b-a3b-mmascout-df2/Qwen4-35B-A3B-MMAScout-DF2.rad" },
    @{ Id = 8; Name = "[AMD Strix Halo .rad] Qwen3.8-Flash-Next MMAScout";                     Size = "111.18 GiB"; Alias = "amd-qfn";                         Ctx = 262144; Slots = 4; Kv = "k8v4";  Path = "amd/qwen38-flash-next-mmascout/Qwen3.8-Flash-Next-MMAScout.rad" }
)

Write-Host "`n[3/4] Available Published Models on Hugging Face ($HFRepo):" -ForegroundColor Yellow
foreach ($m in $Catalog) {
    Write-Host ("  [{0}] {1,-72} ({2})" -f $m.Id, $m.Name, $m.Size)
}
Write-Host ""
$choiceRaw = Read-Host "Enter model number(s) to download (comma-separated, e.g. 1 or 1,2; Enter for default [1])"
if ([string]::IsNullOrWhiteSpace($choiceRaw)) { $choiceRaw = "1" }
$selectedIds = $choiceRaw -split "," | ForEach-Object { [int]($_.Trim()) }
$selected = $Catalog | Where-Object { $selectedIds -contains $_.Id }

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

# 16-thread parallel HTTP Range downloader helper
$DlScript = @'
import os, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

url, out_path = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, method="HEAD")
with urllib.request.urlopen(req) as resp:
    final_url = resp.geturl()
    total = int(resp.headers["Content-Length"])

if os.path.exists(out_path) and os.path.getsize(out_path) == total:
    print(f"  Already downloaded: {out_path} ({total/1024**3:.2f} GiB)")
    sys.exit(0)

print(f"  Downloading {os.path.basename(out_path)} ({total/1024**3:.2f} GiB) with 16 parallel streams...")
tmp = out_path + ".part"
with open(tmp, "wb") as f:
    f.truncate(total)

done, lock, t0, last = 0, threading.Lock(), time.time(), 0.0
chunk = 16 * 1024 * 1024

def fetch(start, end):
    global done, last
    for attempt in range(5):
        try:
            r = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(r, timeout=60) as resp:
                data = resp.read()
            if len(data) != (end - start + 1):
                raise IOError("short read")
            with open(tmp, "r+b") as f:
                f.seek(start)
                f.write(data)
            with lock:
                done += len(data)
                now = time.time()
                if now - last >= 2.0 or done == total:
                    last = now
                    dt = max(now - t0, 0.1)
                    mbps = done / 1048576 / dt
                    eta = (total - done) / max(done / dt, 1) / 60
                    print(f"    {done/1024**3:6.2f}/{total/1024**3:.2f} GiB ({100*done/total:5.1f}%) | {mbps:5.1f} MB/s | ETA {eta:4.1f}m", flush=True)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))

ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
with ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(lambda se: fetch(*se), ranges))
os.replace(tmp, out_path)
print(f"  Done: {out_path}")
'@

$DlScriptPath = Join-Path $env:TEMP "radisalt_fast_dl.py"
Set-Content -Path $DlScriptPath -Value $DlScript -Encoding UTF8

$ConfigModels = @()
foreach ($m in $selected) {
    $fileName = Split-Path $m.Path -Leaf
    $destPath = Join-Path $ModelsDir $fileName
    $url = "https://huggingface.co/$HFRepo/resolve/main/$($m.Path)"
    & $PythonExe $DlScriptPath $url $destPath

    if ($fileName.EndsWith(".basalt") -and $m.Alias -ne "deepseek-v4.1-flash-1214-p2") {
        $ConfigModels += [ordered]@{
            model         = $destPath
            alias         = $m.Alias
            "max-context" = $m.Ctx
            "max-running" = $m.Slots
            kv            = $m.Kv
        }
    }
}

# 5. Generate radisalt-serve.local.json
$ConfigPath = Join-Path $InstallDir "models\radisalt-serve.local.json"
$ConfigObj = [ordered]@{
    version = 2
    server  = [ordered]@{ host = "127.0.0.1"; port = $Port }
    engine  = [ordered]@{
        gpu                = 0
        vision             = "off"
        "resident-experts" = $true
        "ple-io"           = "direct"
        "vram-reserve-mib" = 800
        "ram-reserve-mib"  = 10240
    }
    models  = $ConfigModels
}
$ConfigObj | ConvertTo-Json -Depth 6 | Set-Content -Path $ConfigPath -Encoding UTF8

# 6. Create a one-click launcher script (auto-opens browser once ready + saves logs)
$LauncherPath = Join-Path $InstallDir "start-radisalt.ps1"
$LogsDir = Join-Path $InstallDir "logs"
$Launcher = @"
`$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "$LogsDir" | Out-Null
`$LogFile = Join-Path "$LogsDir" "server.log"
Set-Location "$InstallDir\engines\cuda"
Write-Host "Starting RadiSalt-MMAScout on http://127.0.0.1:$Port ..." -ForegroundColor Green
Write-Host "Server log : `$LogFile" -ForegroundColor DarkGray
Write-Host "Engine log : `$env:USERPROFILE\.cache\basalt\<hash>\engine.log" -ForegroundColor DarkGray

# Open browser automatically once the server is listening
Start-Job -ScriptBlock {
    param(`$url)
    for (`$i = 0; `$i -lt 90; `$i++) {
        try {
            `$r = Invoke-WebRequest -UseBasicParsing -Uri "`$url/v1/models" -TimeoutSec 2
            if (`$r.StatusCode -eq 200) {
                Start-Process `$url
                break
            }
        } catch {}
        Start-Sleep -Milliseconds 500
    }
} -ArgumentList "http://127.0.0.1:$Port" | Out-Null

& "$PythonExe" -m serve.server --engine-bin "$($BasaltExe.FullName)" --config "$ConfigPath" 2>&1 | Tee-Object -FilePath `$LogFile
"@
Set-Content -Path $LauncherPath -Value $Launcher -Encoding UTF8

Write-Host "`n[4/4] Install complete!" -ForegroundColor Green
Write-Host "  Config   : $ConfigPath"
Write-Host "  Launcher : $LauncherPath"
Write-Host "  Logs     : $LogsDir\server.log"
Write-Host "  Web UI   : http://127.0.0.1:$Port (auto-opens when ready)`n"

$launchNow = Read-Host "Start RadiSalt-MMAScout server now? (Y/n)"
if ($launchNow -ne "n" -and $launchNow -ne "N") {
    & $LauncherPath
}
