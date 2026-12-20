param(
    [string]$OutFile = "C:\Projects\MMAScout-Strix-Halo\cache\orch-resources.json",
    [string]$StopFile = "C:\Projects\MMAScout-Strix-Halo\cache\orch-resources.stop"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Path (Split-Path $OutFile) -Force | Out-Null
if (Test-Path $StopFile) { Remove-Item $StopFile -Force }

$enginePaths = @()
$memPath = $null
$prevProcCpu = $null
$prevStamp = $null
$cpuCount = [Environment]::ProcessorCount

function Find-RadianceCounters {
    $proc = Get-Process radiance -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $proc) { return }
    $script:enginePaths = @()
    $script:memPath = $null
    try {
        $eng = Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction Stop
        $script:enginePaths = @(
            $eng.CounterSamples |
                Where-Object { $_.InstanceName -like "pid_$($proc.Id)_*" } |
                Select-Object -ExpandProperty Path
        )
    } catch {}
    try {
        $mem = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop
        $hit = $mem.CounterSamples |
            Where-Object { $_.InstanceName -like "pid_$($proc.Id)_*" } |
            Sort-Object CookedValue -Descending |
            Select-Object -First 1
        if ($hit) { $script:memPath = $hit.Path }
    } catch {}
}

Find-RadianceCounters

while (-not (Test-Path $StopFile)) {
    $proc = Get-Process radiance -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($proc -and $enginePaths.Count -eq 0) { Find-RadianceCounters }

    $cpu = $null
    try {
        $cpuSample = Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction Stop
        $cpu = [math]::Round($cpuSample.CounterSamples[0].CookedValue, 1)
    } catch {}

    $os = Get-CimInstance Win32_OperatingSystem
    $ramTotal = [math]::Round(($os.TotalVisibleMemorySize * 1KB) / 1GB, 2)
    $ramAvail = [math]::Round(($os.FreePhysicalMemory * 1KB) / 1GB, 2)
    $ramUsed = [math]::Round($ramTotal - $ramAvail, 2)

    $radWs = $null
    $radCpu = $null
    if ($proc) {
        $radWs = [math]::Round($proc.WorkingSet64 / 1GB, 2)
        $now = Get-Date
        if ($null -ne $prevProcCpu -and $null -ne $prevStamp) {
            $dt = ($now - $prevStamp).TotalSeconds
            if ($dt -gt 0) {
                $radCpu = [math]::Round((($proc.CPU - $prevProcCpu) / $dt) / $cpuCount * 100, 1)
            }
        }
        $prevProcCpu = $proc.CPU
        $prevStamp = $now
    }

    $gpu = $null
    if ($enginePaths.Count -gt 0) {
        try {
            $engNow = Get-Counter $enginePaths -ErrorAction Stop
            $gpu = [math]::Round((($engNow.CounterSamples | Measure-Object CookedValue -Maximum).Maximum), 1)
            if ($gpu -gt 100) { $gpu = 100 }
        } catch {
            $enginePaths = @()
        }
    }

    $gpuDed = $null
    if ($memPath) {
        try {
            $memNow = Get-Counter $memPath -ErrorAction Stop
            $gpuDed = [math]::Round($memNow.CounterSamples[0].CookedValue / 1GB, 2)
        } catch {
            $memPath = $null
        }
    }

    $row = [ordered]@{
        ts = (Get-Date).ToString("HH:mm:ss")
        cpu_pct = $cpu
        ram_used_gib = $ramUsed
        ram_avail_gib = $ramAvail
        radiance_ws_gib = $radWs
        radiance_cpu_pct = $radCpu
        gpu_pct = $gpu
        gpu_dedicated_gib = $gpuDed
    }
    $json = $row | ConvertTo-Json -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $written = $false
    for ($attempt = 0; $attempt -lt 5 -and -not $written; $attempt++) {
        $stream = $null
        try {
            $stream = [System.IO.File]::Open(
                $OutFile,
                [System.IO.FileMode]::Create,
                [System.IO.FileAccess]::Write,
                [System.IO.FileShare]::ReadWrite
            )
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush()
            $written = $true
        } catch {
            Start-Sleep -Milliseconds 40
        } finally {
            if ($null -ne $stream) { $stream.Dispose() }
        }
    }
    Start-Sleep -Milliseconds 400
}
