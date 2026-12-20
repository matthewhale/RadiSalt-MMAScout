# Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
# MMAScout-Ampere (RTX 3060 12 GB sm_86 + 32 GB RAM + NVMe) One-Click Build & Verify Script
$ErrorActionPreference = "Stop"

Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "  MMAScout-Ampere (RTX 3060 12 GB + 32 GB RAM + NVMe) — FlopSter Studios" -ForegroundColor Cyan
Write-Host "==========================================================================" -ForegroundColor Cyan

# 1. Detect GPU & System RAM
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
$ramGib = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$freeGib = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Write-Host "[RAM] Total: $ramGib GiB | Free: $freeGib GiB (MMAScout reserves >=10 GiB for Windows)" -ForegroundColor Green

# 2. Locate CUDA nvcc (BOTH CUDA 12.x and CUDA 13.x natively support sm_86 Ampere!)
$nvcc = $null
$cudaRoots = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending
if ($cudaRoots) {
    $nvcc = Join-Path $cudaRoots[0].FullName "bin\nvcc.exe"
}
if (-not $nvcc -or -not (Test-Path $nvcc)) {
    $nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvccCmd) { $nvcc = $nvccCmd.Source }
}
if (-not $nvcc) {
    throw "CUDA nvcc not found! Install CUDA Toolkit 12.8 or 13.x for Windows (sm_86 Ampere support)."
}
Write-Host "[CUDA] Using: $nvcc" -ForegroundColor Green
& $nvcc --version | Select-String "release"

# 3. Locate MSVC vcvars64.bat
$vcvars = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $vcvars) {
    throw "MSVC x64 Build Tools not found! Install Visual Studio 2022 Build Tools (Desktop development with C++)."
}
Write-Host "[MSVC] Using: $vcvars" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path "$PSScriptRoot\bin" | Out-Null

# 4. Build mmascout_3060_bench.exe (-arch=sm_86) + mmascout_shared_kv_bench.exe
$cmd1 = "call `"$vcvars`" >nul && `"$nvcc`" -O3 -std=c++20 -arch=sm_86 -I`"$PSScriptRoot\include`" `"$PSScriptRoot\src\scout\pascal_kernels.cu`" `"$PSScriptRoot\src\scout\ampere_3060_bench.cu`" `"$PSScriptRoot\src\scout\shared_kv_radix.cpp`" -o `"$PSScriptRoot\bin\mmascout_3060_bench.exe`""
Write-Host "`n[BUILD 1/2] Compiling mmascout_3060_bench.exe (-arch=sm_86)..." -ForegroundColor Yellow
cmd /c $cmd1
if ($LASTEXITCODE -ne 0) { throw "Failed to build mmascout_3060_bench.exe" }

$cmd2 = "call `"$vcvars`" >nul && cl /O2 /EHsc /std:c++20 /I`"$PSScriptRoot\include`" `"$PSScriptRoot\src\scout\shared_kv_radix.cpp`" `"$PSScriptRoot\src\scout\shared_kv_bench.cpp`" /Fe:`"$PSScriptRoot\bin\mmascout_shared_kv_bench.exe`""
Write-Host "[BUILD 2/2] Compiling mmascout_shared_kv_bench.exe (C++20 SharedKvRadixCache)..." -ForegroundColor Yellow
cmd /c $cmd2
if ($LASTEXITCODE -ne 0) { throw "Failed to build mmascout_shared_kv_bench.exe" }

# 5. Run Both Benchmarks!
Write-Host "`n================ RUNNING RTX 3060 3-TIER (VRAM / RAM / NVMe) BENCHMARK ================" -ForegroundColor Cyan
& "$PSScriptRoot\bin\mmascout_3060_bench.exe"

Write-Host "`n================ RUNNING GEN 6 SHARED RADIX KV BENCHMARK ================" -ForegroundColor Cyan
& "$PSScriptRoot\bin\mmascout_shared_kv_bench.exe"
