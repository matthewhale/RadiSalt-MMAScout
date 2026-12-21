@echo off
setlocal
title RadiSalt-MMAScout Windows Installer
echo.
echo === RadiSalt-MMAScout One-Click Installer ===
echo Downloading latest install-radisalt.ps1 from GitHub...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/install-radisalt.ps1' -OutFile '%TEMP%\install-radisalt.ps1'; & '%TEMP%\install-radisalt.ps1'"
if errorlevel 1 (
    echo.
    echo Installer exited with error code %ERRORLEVEL%.
    pause
)
endlocal
