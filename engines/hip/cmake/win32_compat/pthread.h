/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
/* Minimal POSIX <pthread.h> shim covering Radiance's thread naming and affinity calls. */
#ifndef _WIN32
#include_next <pthread.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdint>
#include <cstring>

typedef HANDLE pthread_t;

#ifndef CPU_SETSIZE
#define CPU_SETSIZE 64
#endif

typedef struct { uint64_t mask; } cpu_set_t;
static inline void CPU_ZERO(cpu_set_t* s) { s->mask = 0; }
static inline void CPU_SET(int cpu, cpu_set_t* s) {
    if (cpu >= 0 && cpu < 64) s->mask |= (1ull << cpu);
}
static inline int CPU_ISSET(int cpu, const cpu_set_t* s) {
    return (cpu >= 0 && cpu < 64) ? (int)((s->mask >> cpu) & 1ull) : 0;
}

static inline pthread_t pthread_self(void) { return GetCurrentThread(); }

static inline int pthread_setname_np(pthread_t thr, const char* name) {
    if (!name) return 0;
    wchar_t wbuf[64];
    int n = MultiByteToWideChar(CP_UTF8, 0, name, -1, wbuf, 64);
    if (n > 0) {
        typedef HRESULT(WINAPI* SetThrDescFn)(HANDLE, PCWSTR);
        static auto fn = (SetThrDescFn)GetProcAddress(GetModuleHandleA("kernel32.dll"),
                                                      "SetThreadDescription");
        if (fn) fn(thr, wbuf);
    }
    return 0;
}

static inline int pthread_setaffinity_np(pthread_t thr, size_t, const cpu_set_t* set) {
    if (!set || !set->mask) return 0;
    return SetThreadAffinityMask(thr, (DWORD_PTR)set->mask) ? 0 : -1;
}
#endif
