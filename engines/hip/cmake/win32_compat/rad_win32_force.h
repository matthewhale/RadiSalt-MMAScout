/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
/* Force-included on Windows (C/C++/HIP host) to supply POSIX macros/functions
 * that Radiance expects from <sys/stat.h>, <time.h>, <stdio.h>, <signal.h>. */
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#ifndef RAD_WIN32_STAT64_DEFINED
#define RAD_WIN32_STAT64_DEFINED
#define stat  _stat64
#define fstat _fstat64
#endif
#include <direct.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>
#include <stdint.h>

/* Windows CRT defines off_t as 32-bit long and lseek as 32-bit; Radiance uses
 * (off_t) casts and ::lseek() on multi-GB checkpoint and .rad files (>2 GiB). */
#ifndef RAD_WIN32_OFF64_DEFINED
#define RAD_WIN32_OFF64_DEFINED
#define off_t int64_t
#define lseek _lseeki64
#endif

#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_IWGRP
#define S_IWGRP 0020
#endif
#ifndef S_IWOTH
#define S_IWOTH 0002
#endif
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static inline char* realpath(const char* path, char* resolved) {
    return _fullpath(resolved, path, PATH_MAX);
}
static inline int lstat(const char* path, struct _stat64* st) { return _stat64(path, st); }
static inline int link(const char* oldp, const char* newp) {
    return rename(oldp, newp);
}
static inline char* mkdtemp(char* tmpl) {
    if (!_mktemp(tmpl)) return NULL;
    return _mkdir(tmpl) == 0 ? tmpl : NULL;
}

#ifndef RAD_WIN32_SSIZE_DEFINED
#define RAD_WIN32_SSIZE_DEFINED
typedef intptr_t ssize_t;
typedef int pid_t;
typedef unsigned int mode_t;
#endif

static inline struct tm* gmtime_r(const time_t* t, struct tm* out) {
    return gmtime_s(out, t) == 0 ? out : NULL;
}
static inline struct tm* localtime_r(const time_t* t, struct tm* out) {
    return localtime_s(out, t) == 0 ? out : NULL;
}
static inline unsigned int geteuid(void) { return 0; }

static inline ssize_t getline(char** lineptr, size_t* n, FILE* stream) {
    if (!lineptr || !n || !stream) { errno = EINVAL; return -1; }
    if (!*lineptr || *n == 0) {
        *n = 256;
        *lineptr = (char*)malloc(*n);
        if (!*lineptr) return -1;
    }
    size_t pos = 0;
    for (;;) {
        int c = fgetc(stream);
        if (c == EOF) {
            if (pos == 0) return -1;
            break;
        }
        if (pos + 2 > *n) {
            size_t nn = (*n) * 2;
            char* p = (char*)realloc(*lineptr, nn);
            if (!p) return -1;
            *lineptr = p;
            *n = nn;
        }
        (*lineptr)[pos++] = (char)c;
        if (c == '\n') break;
    }
    (*lineptr)[pos] = '\0';
    return (ssize_t)pos;
}

#ifdef __cplusplus
inline int mkdir(const char* path, unsigned int) { return _mkdir(path); }
#endif

#endif
