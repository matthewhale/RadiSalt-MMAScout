/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
/* Minimal POSIX <unistd.h> shim for native Windows builds of Radiance. */
#ifndef _WIN32
#include_next <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#include <io.h>
#include <process.h>
#include <direct.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <cstdint>
#include <cerrno>
#include <cstdlib>

#ifndef RAD_WIN32_SSIZE_DEFINED
#define RAD_WIN32_SSIZE_DEFINED
typedef intptr_t ssize_t;
typedef int pid_t;
typedef unsigned int mode_t;
#endif

#ifndef STDIN_FILENO
#define STDIN_FILENO  0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif

#ifndef F_OK
#define F_OK 0
#define W_OK 2
#define R_OK 4
#define X_OK 0
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef O_NOATIME
#define O_NOATIME 0
#endif
#ifndef O_SYNC
#define O_SYNC 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE         1
#define _SC_PAGE_SIZE        1
#define _SC_NPROCESSORS_ONLN 2
#define _SC_PHYS_PAGES       3
#endif

static inline long sysconf(int name) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (name == _SC_PAGESIZE) return (long)si.dwPageSize;
    if (name == _SC_NPROCESSORS_ONLN) return (long)si.dwNumberOfProcessors;
    if (name == _SC_PHYS_PAGES) {
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) return (long)(ms.ullTotalPhys / si.dwPageSize);
    }
    return -1;
}

static inline int getpagesize(void) {
    return (int)sysconf(_SC_PAGESIZE);
}

static inline ssize_t pread(int fd, void* buf, size_t count, int64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    size_t done = 0;
    uint8_t* dst = (uint8_t*)buf;
    while (done < count) {
        DWORD chunk = (count - done) > 0x40000000u ? 0x40000000u : (DWORD)(count - done);
        OVERLAPPED ov{};
        uint64_t off = (uint64_t)(offset + (int64_t)done);
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD n = 0;
        if (!ReadFile(h, dst + done, chunk, &n, &ov)) {
            DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) break;
            errno = EIO;
            return done ? (ssize_t)done : -1;
        }
        if (n == 0) break;
        done += n;
        if (n < chunk) break;
    }
    return (ssize_t)done;
}

static inline ssize_t pwrite(int fd, const void* buf, size_t count, int64_t offset) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    size_t done = 0;
    const uint8_t* src = (const uint8_t*)buf;
    while (done < count) {
        DWORD chunk = (count - done) > 0x40000000u ? 0x40000000u : (DWORD)(count - done);
        OVERLAPPED ov{};
        uint64_t off = (uint64_t)(offset + (int64_t)done);
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD n = 0;
        if (!WriteFile(h, src + done, chunk, &n, &ov)) {
            errno = EIO;
            return done ? (ssize_t)done : -1;
        }
        if (n == 0) break;
        done += n;
    }
    return (ssize_t)done;
}

static inline int fsync(int fd) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    return FlushFileBuffers(h) ? 0 : -1;
}

static inline int fdatasync(int fd) { return fsync(fd); }

static inline int ftruncate(int fd, int64_t length) {
    return _chsize_s(fd, length) == 0 ? 0 : -1;
}

static inline int posix_fadvise(int, int64_t, int64_t, int) { return 0; }
#ifndef POSIX_FADV_RANDOM
#define POSIX_FADV_NORMAL     0
#define POSIX_FADV_RANDOM     1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED   3
#define POSIX_FADV_DONTNEED   4
#endif

static inline int posix_memalign(void** memptr, size_t alignment, size_t size) {
    if (!memptr) return EINVAL;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    void* p = _aligned_malloc(size ? size : alignment, alignment);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}

static inline unsigned int sleep(unsigned int seconds) {
    Sleep(seconds * 1000u);
    return 0;
}

static inline int usleep(unsigned int usec) {
    Sleep((usec + 999u) / 1000u);
    return 0;
}

static inline int getpid(void) { return _getpid(); }
static inline int isatty(int fd) { return _isatty(fd); }
static inline int access(const char* p, int m) { return _access(p, m); }
static inline int unlink(const char* p) { return _unlink(p); }
static inline int rmdir(const char* p) { return _rmdir(p); }
static inline char* getcwd(char* buf, size_t sz) { return _getcwd(buf, (int)sz); }
static inline int64_t lseek64_win(int fd, int64_t off, int whence) { return _lseeki64(fd, off, whence); }
#endif
