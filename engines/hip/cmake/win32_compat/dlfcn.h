/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
/* Minimal POSIX <dlfcn.h> shim on Win32 LoadLibraryA / GetProcAddress. */
#ifndef _WIN32
#include_next <dlfcn.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>

#define RTLD_LAZY   0x0001
#define RTLD_NOW    0x0002
#define RTLD_LOCAL  0x0000
#define RTLD_GLOBAL 0x0100
#define RTLD_NODELETE 0x1000
#define RTLD_NOLOAD   0x0004
#define RTLD_DEFAULT  ((void*)0)
#define RTLD_NEXT     ((void*)-1)

static thread_local char g_rad_dlerr_buf[256] = {0};
static thread_local bool g_rad_dlerr_set = false;

static inline void* dlopen(const char* filename, int flags) {
    g_rad_dlerr_set = false;
    HMODULE h = nullptr;
    if (!filename) {
        h = GetModuleHandleA(nullptr);
    } else if (flags & RTLD_NOLOAD) {
        h = GetModuleHandleA(filename);
    } else {
        h = LoadLibraryExA(filename, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!h) h = LoadLibraryA(filename);
    }
    if (!h) {
        DWORD err = GetLastError();
        std::snprintf(g_rad_dlerr_buf, sizeof(g_rad_dlerr_buf),
                      "LoadLibrary(%s) failed: Win32 error %lu",
                      filename ? filename : "<self>", (unsigned long)err);
        g_rad_dlerr_set = true;
    }
    return (void*)h;
}

static inline void* dlsym(void* handle, const char* symbol) {
    g_rad_dlerr_set = false;
    HMODULE h = (handle == RTLD_DEFAULT || handle == RTLD_NEXT)
                    ? GetModuleHandleA(nullptr)
                    : (HMODULE)handle;
    void* p = (void*)GetProcAddress(h, symbol);
    if (!p) {
        DWORD err = GetLastError();
        std::snprintf(g_rad_dlerr_buf, sizeof(g_rad_dlerr_buf),
                      "GetProcAddress(%s) failed: Win32 error %lu",
                      symbol ? symbol : "<null>", (unsigned long)err);
        g_rad_dlerr_set = true;
    }
    return p;
}

static inline int dlclose(void* handle) {
    g_rad_dlerr_set = false;
    if (!handle || handle == GetModuleHandleA(nullptr)) return 0;
    return FreeLibrary((HMODULE)handle) ? 0 : -1;
}

static inline const char* dlerror(void) {
    if (!g_rad_dlerr_set) return nullptr;
    g_rad_dlerr_set = false;
    return g_rad_dlerr_buf;
}
#endif
