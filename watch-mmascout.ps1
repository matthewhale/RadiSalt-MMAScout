# MMAScout Live Download & Splice Monitor (PowerShell 5.1 & 7)
# Usage:
#   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/watch-mmascout.ps1 | iex
# Optional custom folder:
#   $env:MMASCOUT_WATCH_DIR = "C:\models"; irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/watch-mmascout.ps1 | iex

$WatchDir = if ($env:MMASCOUT_WATCH_DIR) { $env:MMASCOUT_WATCH_DIR } else { "C:\models" }
$CacheDir = Join-Path $WatchDir ".mmascout_cache"
$ProgFile = Join-Path $CacheDir ".mmascout_progress.json"

Write-Host "Watching MMAScout progress in: $WatchDir (Ctrl+C to exit)" -ForegroundColor Cyan

while ($true) {
    Clear-Host
    Write-Host "=== MMAScout Live Download & Splice Monitor ($(Get-Date -Format 'HH:mm:ss')) ===" -ForegroundColor Cyan
    Write-Host "Folder: $WatchDir`n"

    if (Test-Path $ProgFile) {
        try {
            $p = Get-Content $ProgFile -Raw | ConvertFrom-Json
            $doneG = [math]::Round($p.done_bytes / 1GB, 2)
            $totG  = [math]::Round($p.total_bytes / 1GB, 2)
            $etaM  = [math]::Round($p.eta_s / 60.0, 1)
            $barW  = 32
            $fill  = [math]::Min($barW, [math]::Max(0, [int]([math]::Round(($p.pct / 100.0) * $barW))))
            $bar   = ("#" * $fill) + ("-" * ($barW - $fill))
            Write-Host "ACTIVE DOWNLOAD: $($p.file)" -ForegroundColor Yellow
            Write-Host ("  [$bar] {0:N1}%  |  {1:N2} / {2:N2} GiB  |  {3:N1} MB/s  |  ETA {4:N1} min  (at {5})" -f $p.pct, $doneG, $totG, $p.mbps, $etaM, $p.updated) -ForegroundColor Green
            Write-Host ""
        } catch {}
    } else {
        Write-Host "Waiting for active download telemetry (.mmascout_progress.json)..." -ForegroundColor DarkGray
    }

    if (Test-Path $CacheDir) {
        Write-Host "Cache ($CacheDir):" -ForegroundColor White
        Get-ChildItem $CacheDir -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike ".*" } | Sort-Object LastWriteTime -Descending | ForEach-Object {
            $gib = [math]::Round($_.Length / 1GB, 2)
            Write-Host ("  {0,-58} {1,7:N2} GiB  ({2})" -f $_.Name, $gib, $_.LastWriteTime.ToString("HH:mm:ss"))
        }
        Write-Host ""
    }

    if (Test-Path $WatchDir) {
        Write-Host "Output Models ($WatchDir):" -ForegroundColor White
        Get-ChildItem $WatchDir -File -Filter "*.gguf*" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | ForEach-Object {
            $gib = [math]::Round($_.Length / 1GB, 2)
            Write-Host ("  {0,-58} {1,7:N2} GiB  ({2})" -f $_.Name, $gib, $_.LastWriteTime.ToString("HH:mm:ss"))
        }
    }

    Start-Sleep -Seconds 2
}
