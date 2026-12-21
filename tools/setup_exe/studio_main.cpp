// MMAScout-Studio.exe — Standalone Zero-Dependency Windows Launcher (v0.1.3)
// Requires NO Git and NO pre-installed Python!
// Downloads latest MMAScout Studio scripts + presets from GitHub (zip),
// auto-fetches official Python 3.12 embeddable (~11 MB) only if Python isn't installed,
// and launches the Unified MMAScout Studio Web UI at http://127.0.0.1:8088/studio.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <urlmon.h>
#include <cstdio>
#include <string>

#pragma comment(lib, "urlmon.lib")

int main() {
    SetConsoleTitleA("MMAScout Studio v0.1.3");
    std::printf("\n==================================================\n");
    std::printf("  MMAScout Unified Studio v0.1.3\n");
    std::printf("  Engine-Agnostic Bookend Splicer & Model Hub\n");
    std::printf("  Works on ANY GPU (1080/2080Ti/3080Ti/50-series)\n");
    std::printf("==================================================\n\n");

    char tempDir[MAX_PATH] = {};
    if (!GetTempPathA(MAX_PATH, tempDir)) {
        std::fprintf(stderr, "ERROR: Failed to locate TEMP directory.\n");
        system("pause");
        return 1;
    }

    std::string ps1Path = std::string(tempDir) + "launch-mmascout-studio.ps1";
    const char* url = "https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/launch-mmascout-studio.ps1";

    std::printf("Fetching latest MMAScout Studio launcher from GitHub...\n");
    DeleteFileA(ps1Path.c_str());
    HRESULT hr = URLDownloadToFileA(nullptr, url, ps1Path.c_str(), 0, nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "ERROR: Failed to download launcher (HRESULT 0x%08lX).\n", (unsigned long)hr);
        system("pause");
        return 1;
    }

    std::string cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"" + ps1Path + "\"";
    std::printf("Starting MMAScout Studio (no Git required)...\n\n");

    STARTUPINFOA si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::string mutableCmd = cmd;

    if (!CreateProcessA(
            nullptr,
            &mutableCmd[0],
            nullptr,
            nullptr,
            TRUE,
            0,
            nullptr,
            nullptr,
            &si,
            &pi)) {
        std::fprintf(stderr, "ERROR: Failed to launch PowerShell (error %lu).\n", GetLastError());
        system("pause");
        return 1;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 0;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    if (exitCode != 0) {
        std::printf("\nMMAScout Studio exited with code %lu.\n", exitCode);
        system("pause");
    }
    return (int)exitCode;
}
