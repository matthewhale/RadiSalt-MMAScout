/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#include <io.h>
#include <stdint.h>
#include <errno.h>

#define PROT_NONE  0
#define PROT_READ  1
#define PROT_WRITE 2
#define PROT_EXEC  4

#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_NORESERVE 0x4000
#define MAP_POPULATE  0x8000
#define MAP_FAILED    ((void*)(intptr_t)-1)

#define MREMAP_MAYMOVE 1
#define MREMAP_FIXED   2

#define MADV_NORMAL     0
#define MADV_RANDOM     1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED   3
#define MADV_DONTNEED   4
#define MADV_HUGEPAGE   14
#define MADV_NOHUGEPAGE 15

#define POSIX_MADV_NORMAL     0
#define POSIX_MADV_RANDOM     1
#define POSIX_MADV_SEQUENTIAL 2
#define POSIX_MADV_WILLNEED   3
#define POSIX_MADV_DONTNEED   4

#define MS_ASYNC      1
#define MS_INVALIDATE 2
#define MS_SYNC       4

#define MLOCK_ONFAULT 0x01

static inline DWORD rad_win_protect(int prot) {
    if (prot == PROT_NONE) return PAGE_NOACCESS;
    if (prot & PROT_WRITE) return (prot & PROT_EXEC) ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
    return (prot & PROT_EXEC) ? PAGE_EXECUTE_READ : PAGE_READONLY;
}

static inline void* mmap(void* addr, size_t length, int prot, int flags, int fd, int64_t offset) {
    if (length == 0) { errno = EINVAL; return MAP_FAILED; }
    if ((flags & MAP_ANONYMOUS) || fd < 0) {
        DWORD flAlloc = (prot == PROT_NONE) ? MEM_RESERVE : (MEM_RESERVE | MEM_COMMIT);
        void* p = VirtualAlloc((flags & MAP_FIXED) ? addr : nullptr, length, flAlloc, rad_win_protect(prot));
        if (!p) { errno = ENOMEM; return MAP_FAILED; }
        return p;
    }
    HANDLE fh = (HANDLE)_get_osfhandle(fd);
    if (fh == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    DWORD flProtect = (prot & PROT_WRITE) ? ((flags & MAP_PRIVATE) ? PAGE_WRITECOPY : PAGE_READWRITE) : PAGE_READONLY;
    HANDLE fm = CreateFileMappingA(fh, nullptr, flProtect, 0, 0, nullptr);
    if (!fm) { errno = EACCES; return MAP_FAILED; }
    DWORD access = (prot & PROT_WRITE) ? ((flags & MAP_PRIVATE) ? FILE_MAP_COPY : FILE_MAP_WRITE) : FILE_MAP_READ;
    void* p = MapViewOfFile(fm, access, (DWORD)((uint64_t)offset >> 32), (DWORD)((uint64_t)offset & 0xFFFFFFFFull), length);
    CloseHandle(fm);
    if (!p) { errno = ENOMEM; return MAP_FAILED; }
    return p;
}

static inline int munmap(void* addr, size_t) {
    if (!addr || addr == MAP_FAILED) return 0;
    if (UnmapViewOfFile(addr)) return 0;
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}

static inline int mprotect(void* addr, size_t len, int prot) {
    DWORD oldp = 0;
    return VirtualProtect(addr, len, rad_win_protect(prot), &oldp) ? 0 : -1;
}

static inline void* mremap(void*, size_t, size_t, int, ...) {
    errno = ENOSYS;
    return MAP_FAILED;
}

static inline int madvise(void* addr, size_t length, int advice) {
    if (advice == MADV_WILLNEED && addr && length) {
        WIN32_MEMORY_RANGE_ENTRY rng{ addr, length };
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &rng, 0);
    }
    return 0;
}

static inline int mincore(void*, size_t length, unsigned char* vec) {
    size_t pages = (length + 4095) / 4096;
    for (size_t i = 0; i < pages; ++i) vec[i] = 1;
    return 0;
}

static inline int mlock(const void* addr, size_t len) {
    return VirtualLock((LPVOID)addr, len) ? 0 : -1;
}
static inline int mlock2(const void* addr, size_t len, unsigned int) {
    return VirtualLock((LPVOID)addr, len) ? 0 : -1;
}
static inline int munlock(const void* addr, size_t len) {
    return VirtualUnlock((LPVOID)addr, len) ? 0 : -1;
}
static inline int msync(void* addr, size_t len, int) {
    return FlushViewOfFile(addr, len) ? 0 : -1;
}
static inline int posix_madvise(void* addr, size_t len, int advice) {
    return madvise(addr, len, advice);
}
