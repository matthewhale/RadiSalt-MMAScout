# Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
# MMAScout-Pascal (sm_61 / GTX 1080 Ti 11 GB, Windows 10) One-Click Build & Verify Script
$ErrorActionPreference = "Stop"

Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "  MMAScout-Pascal (sm_61) Builder & Benchmark — FlopSter Studios" -ForegroundColor Cyan
Write-Host "==========================================================================" -ForegroundColor Cyan

# 1. Detect GPU
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

# 2. Locate CUDA 12.x nvcc (CUDA 13+ dropped sm_61; Pascal requires CUDA 12.0 - 12.8!)
$nvcc = $null
$cudaRoots = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match "^v12\." } | Sort-Object Name -Descending
if ($cudaRoots) {
    $nvcc = Join-Path $cudaRoots[0].FullName "bin\nvcc.exe"
}
if (-not $nvcc -or -not (Test-Path $nvcc)) {
    $nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvccCmd) { $nvcc = $nvccCmd.Source }
}
if (-not $nvcc) {
    throw "CUDA 12.x nvcc not found! Install CUDA Toolkit 12.6 or 12.8 for Windows 10 (sm_61 support)."
}
Write-Host "[CUDA] Using: $nvcc" -ForegroundColor Green
& $nvcc --version | Select-String "release"

# 3. Locate MSVC vcvars64.bat
$vcvars = @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $vcvars) {
    throw "MSVC x64 Build Tools not found! Install Visual Studio 2022 Build Tools (Desktop development with C++)."
}
Write-Host "[MSVC] Using: $vcvars" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path "$PSScriptRoot\bin" | Out-Null

# 4. Build mmascout_pascal_bench.exe (-arch=sm_61) + mmascout_shared_kv_bench.exe
$cmd1 = "call `"$vcvars`" >nul && `"$nvcc`" -O3 -std=c++20 -arch=sm_61 -I`"$PSScriptRoot\include`" `"$PSScriptRoot\src\scout\pascal_kernels.cu`" `"$PSScriptRoot\src\scout\pascal_bench.cu`" -o `"$PSScriptRoot\bin\mmascout_pascal_bench.exe`""
Write-Host "`n[BUILD 1/2] Compiling mmascout_pascal_bench.exe (-arch=sm_61)..." -ForegroundColor Yellow
cmd /c $cmd1
if ($LASTEXITCODE -ne 0) { throw "Failed to build mmascout_pascal_bench.exe" }

$cmd2 = "call `"$vcvars`" >nul && cl /O2 /EHsc /std:c++20 /I`"$PSScriptRoot\include`" `"$PSScriptRoot\src\scout\shared_kv_radix.cpp`" `"$PSScriptRoot\src\scout\shared_kv_bench.cpp`" /Fe:`"$PSScriptRoot\bin\mmascout_shared_kv_bench.exe`""
Write-Host "[BUILD 2/2] Compiling mmascout_shared_kv_bench.exe (C++20 SharedKvRadixCache)..." -ForegroundColor Yellow
cmd /c $cmd2
if ($LASTEXITCODE -ne 0) { throw "Failed to build mmascout_shared_kv_bench.exe" }

# 5. Run Both Benchmarks!
Write-Host "`n================ RUNNING PASCAL (sm_61) KERNEL & DMA BENCHMARK ================" -ForegroundColor Cyan
& "$PSScriptRoot\bin\mmascout_pascal_bench.exe"

Write-Host "`n================ RUNNING GEN 6 SHARED RADIX KV BENCHMARK ================" -ForegroundColor Cyan
& "$PSScriptRoot\bin\mmascout_shared_kv_bench.exe"
