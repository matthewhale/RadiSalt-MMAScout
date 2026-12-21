// RadiSalt-MMAScout-Setup.exe — Native Win32 bootstrapper (~120 KB, zero external deps)
// Downloads the latest install-radisalt.ps1 from GitHub and launches it in PowerShell
// with -ExecutionPolicy Bypass so users can double-click to install and download models.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <urlmon.h>
#include <cstdio>
#include <string>

#pragma comment(lib, "urlmon.lib")

int main() {
    SetConsoleTitleA("RadiSalt-MMAScout Engine Setup v0.1.3");
    std::printf("\n==================================================\n");
    std::printf("  RadiSalt-MMAScout Engine Installer v0.1.3\n");
    std::printf("  https://github.com/matthewhale/RadiSalt-MMAScout\n");
    std::printf("==================================================\n\n");

    char tempDir[MAX_PATH] = {};
    if (!GetTempPathA(MAX_PATH, tempDir)) {
        std::fprintf(stderr, "ERROR: Failed to locate TEMP directory.\n");
        system("pause");
        return 1;
    }

    std::string ps1Path = std::string(tempDir) + "install-radisalt.ps1";
    const char* url = "https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/install-radisalt.ps1";

    std::printf("Fetching latest installer script from GitHub...\n");
    DeleteFileA(ps1Path.c_str());
    HRESULT hr = URLDownloadToFileA(nullptr, url, ps1Path.c_str(), 0, nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "ERROR: Failed to download installer script (HRESULT 0x%08lX).\n", (unsigned long)hr);
        std::fprintf(stderr, "Check your internet connection or download manually from:\n  %s\n\n", url);
        system("pause");
        return 1;
    }

    std::string cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"" + ps1Path + "\"";
    std::printf("Launching interactive installer...\n\n");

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
        std::printf("\nInstaller exited with code %lu.\n", exitCode);
        system("pause");
    }
    return (int)exitCode;
}
