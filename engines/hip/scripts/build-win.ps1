param(
    [string[]]$Targets = @("radiance", "rad-convert", "rad-info", "libhalo", "libgeneric", "libavx", "libquant", "qwen4exp_fp8", "gptoss"),
    [int]$Jobs = 16
)
$ErrorActionPreference = "Stop"
$therock = "C:\Projects\LocalLLM\toolchains\therock-10.1"
$msvc    = "C:\Projects\LocalLLM\toolchains\winsysroot\VC\Tools\MSVC\14.44.17.14"
$sdkInc  = "C:\Projects\LocalLLM\toolchains\winsysroot\Windows Kits\10\Include\10.0.26100"
$sdkLib  = "C:\Projects\LocalLLM\toolchains\winsysroot\Windows Kits\10\Lib\10.0.26100"
$env:ROCM_PATH = $therock
$env:PATH = "$therock\bin;$therock\lib\llvm\bin;C:\Projects\LocalLLM\toolchains\bin;C:\Projects\LocalLLM\toolchains\cmake-3.31.6-windows-x86_64\bin;$env:PATH"
$env:INCLUDE = "$msvc\include;$sdkInc\ucrt;$sdkInc\um;$sdkInc\shared"
$env:LIB = "$msvc\lib\x64;$sdkLib\ucrt\x64;$sdkLib\um\x64"
$repo = Split-Path -Parent $PSScriptRoot
& ninja -C "$repo\build" -j $Jobs @Targets
exit $LASTEXITCODE
