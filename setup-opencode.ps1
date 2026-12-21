$ErrorActionPreference = "Stop"
# OpenCode + Local MMAScout / RadiSalt / llama-server Auto-Configurator (Windows)
# Usage:
#   irm https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/setup-opencode.ps1 | iex

Write-Host "`n=== OpenCode + Local MMAScout Setup ===" -ForegroundColor Cyan

# 1. Install OpenCode if not already on PATH
$opencodeCmd = Get-Command "opencode" -ErrorAction SilentlyContinue
if (-not $opencodeCmd) {
    Write-Host "[1/3] Installing OpenCode..." -ForegroundColor Yellow
    $installed = $false

    if (Get-Command "winget" -ErrorAction SilentlyContinue) {
        try {
            winget install --id SST.opencode --accept-source-agreements --accept-package-agreements -e
            $installed = $true
        } catch {
            Write-Host "  winget SST.opencode not available, trying npm..." -ForegroundColor DarkYellow
        }
    }

    if (-not $installed -and (Get-Command "npm" -ErrorAction SilentlyContinue)) {
        npm install -g opencode-ai
        $installed = $true
    }

    if (-not $installed) {
        Write-Host "  Installing Node.js LTS via winget so we can install opencode-ai..." -ForegroundColor Yellow
        if (Get-Command "winget" -ErrorAction SilentlyContinue) {
            winget install --id OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements -e
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
            npm install -g opencode-ai
            $installed = $true
        }
    }

    # Refresh PATH
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    $opencodeCmd = Get-Command "opencode" -ErrorAction SilentlyContinue
    if (-not $opencodeCmd) {
        Write-Host "  OpenCode installed - if 'opencode' is not recognized yet, close and reopen PowerShell." -ForegroundColor Yellow
    }
} else {
    Write-Host "[1/3] OpenCode already installed: $($opencodeCmd.Source)" -ForegroundColor Green
}

# 2. Auto-detect local MMAScout / RadiSalt (8081) or llama-server (8095 / 8080)
Write-Host "[2/3] Checking for a running local MMAScout / llama-server..." -ForegroundColor Yellow
$BaseUrl = "http://127.0.0.1:8081/v1"
$ModelId = "mmascout-local"

foreach ($port in @(8081, 8095, 8080)) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/models" -TimeoutSec 2
        if ($resp -and $resp.data -and $resp.data.Count -gt 0) {
            $BaseUrl = "http://127.0.0.1:$port/v1"
            $ModelId = $resp.data[0].id
            Write-Host "  Found live local server on port $port -> model: $ModelId" -ForegroundColor Green
            break
        }
    } catch {
        # Port not active, try next
    }
}

Write-Host "  Using endpoint : $BaseUrl"
Write-Host "  Default model  : $ModelId"

# 3. Write OpenCode config (~/.config/opencode/opencode.json)
$CfgDir = Join-Path $env:USERPROFILE ".config\opencode"
$CfgPath = Join-Path $CfgDir "opencode.json"
New-Item -ItemType Directory -Force -Path $CfgDir | Out-Null

$cfg = @{
    '$schema' = "https://opencode.ai/config.json"
    model = "mmascout/$ModelId"
    provider = @{
        mmascout = @{
            npm = "@ai-sdk/openai-compatible"
            name = "MMAScout Local"
            options = @{
                baseURL = $BaseUrl
                apiKey = "local-mmascout"
            }
            models = @{
                $ModelId = @{
                    name = "MMAScout ($ModelId)"
                    limit = @{
                        context = 32768
                        output = 16384
                    }
                }
            }
        }
    }
}

$json = $cfg | ConvertTo-Json -Depth 10
[System.IO.File]::WriteAllText($CfgPath, $json, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[3/3] Wrote OpenCode config -> $CfgPath" -ForegroundColor Green

Write-Host "`nAll set! Open a new PowerShell window in any project folder and run:" -ForegroundColor Cyan
Write-Host "  opencode`n" -ForegroundColor White
Write-Host "Tip: If you switch models or ports later, just re-run this script to update opencode.json automatically." -ForegroundColor DarkGray
