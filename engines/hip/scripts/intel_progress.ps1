$Host.UI.RawUI.WindowTitle = 'MMAScout INTEL PROGRESS | AIME 2026 live | v0.10.0'
$log = 'C:\Projects\MMAScout-Strix-Halo\logs\intel-eval-mmascout-qwen4-k8v4-k7-20261220-111309.log'
$aime = 'C:\Projects\MMAScout-Strix-Halo\benches\lb-aime2026-mmascout-qwen4-k8v4-k7.json'
$gpqa = 'C:\Projects\MMAScout-Strix-Halo\benches\lb-gpqa-mmascout-qwen4-k8v4-k7.json'

while ($true) {
    Clear-Host
    Write-Host 'MMAScout-Strix-Halo v0.10.0  |  intelligence evaluation progress' -ForegroundColor Cyan
    Write-Host ('Updated ' + (Get-Date -Format 'HH:mm:ss')) -ForegroundColor DarkGray
    Write-Host ''

    $saved = $null
    try { $saved = Get-Content $aime -Raw -ErrorAction Stop | ConvertFrom-Json } catch {}
    if ($saved) {
        $done = @($saved.tasks).Count
        Write-Host ("Saved AIME 2026 score: {0}/{1} correct on {2} of 30 problems completed" -f $saved.passed, $done, $done) -ForegroundColor Green
        Write-Host ("Saved result file last written: " + (Get-Item $aime).LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')) -ForegroundColor DarkGray
    } else {
        Write-Host 'Saved AIME 2026 result is not readable yet.' -ForegroundColor Yellow
    }

    if (Test-Path $gpqa) {
        try {
            $g = Get-Content $gpqa -Raw | ConvertFrom-Json
            Write-Host ("Saved GPQA-Diamond score: {0}/{1}" -f $g.passed, $g.total) -ForegroundColor Green
        } catch {}
    } else {
        Write-Host 'GPQA-Diamond: not started. It runs after AIME 2026 finishes.' -ForegroundColor DarkGray
    }

    Write-Host ''
    Write-Host 'Engine request in progress' -ForegroundColor Cyan
    try {
        $stats = Invoke-RestMethod 'http://127.0.0.1:8096/stats' -TimeoutSec 3
        $reqs = @($stats.requests)
        if ($reqs.Count -eq 0) {
            Write-Host '  No request is running.' -ForegroundColor Yellow
        }
        foreach ($r in $reqs) {
            $age = [TimeSpan]::FromSeconds([double]$r.age_s)
            Write-Host ("  request {0}  state {1}  generated {2:N0} / {3:N0} output tokens  {4:N1} tok/s  elapsed {5:mm\:ss}" -f $r.id, $r.state, $r.output, $r.max, $r.tps, $age) -ForegroundColor White
        }
        if ($saved) {
            $next = @($saved.tasks).Count + 1
            if ($next -le 30 -and $reqs.Count -gt 0) {
                Write-Host ("  AIME 2026 problem {0}/30 is still generating. Its pass or fail is printed and saved when generation finishes." -f $next) -ForegroundColor Yellow
            }
        }
    } catch {
        Write-Host ('  Engine status unavailable: ' + $_.Exception.Message) -ForegroundColor Red
    }

    $eval = Get-Process -Id 4296 -ErrorAction SilentlyContinue
    if ($eval) {
        Write-Host '  Evaluation process: running' -ForegroundColor Green
    } else {
        Write-Host '  Evaluation process: not running' -ForegroundColor Yellow
    }

    Write-Host ''
    Write-Host 'Evaluation log' -ForegroundColor Cyan
    if (Test-Path $log) {
        Get-Content $log | ForEach-Object {
            if ($_ -match 'FAIL') { Write-Host $_ -ForegroundColor Red }
            elseif ($_ -match 'PASS') { Write-Host $_ -ForegroundColor Green }
            else { Write-Host $_ }
        }
    }

    Start-Sleep -Seconds 1
}
