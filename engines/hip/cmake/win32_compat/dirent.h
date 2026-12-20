/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
/* Minimal POSIX <dirent.h> shim on Win32 FindFirstFileA / FindNextFileA. */
#ifndef _WIN32
#include_next <dirent.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstring>
#include <cstdlib>
#include <cerrno>

#define DT_UNKNOWN 0
#define DT_DIR     4
#define DT_REG     8

struct dirent {
    unsigned char d_type;
    char          d_name[MAX_PATH];
};

typedef struct RadWinDir {
    HANDLE           handle;
    WIN32_FIND_DATAA data;
    struct dirent    ent;
    int              first;
} DIR;

static inline DIR* opendir(const char* path) {
    if (!path || !path[0]) { errno = ENOENT; return nullptr; }
    char pat[MAX_PATH];
    size_t len = std::strlen(path);
    if (len + 3 >= MAX_PATH) { errno = ENAMETOOLONG; return nullptr; }
    std::memcpy(pat, path, len);
    if (pat[len - 1] != '/' && pat[len - 1] != '\\') pat[len++] = '\\';
    pat[len++] = '*';
    pat[len] = '\0';
    DIR* d = (DIR*)std::calloc(1, sizeof(DIR));
    if (!d) { errno = ENOMEM; return nullptr; }
    d->handle = FindFirstFileA(pat, &d->data);
    if (d->handle == INVALID_HANDLE_VALUE) {
        std::free(d);
        errno = ENOENT;
        return nullptr;
    }
    d->first = 1;
    return d;
}

static inline struct dirent* readdir(DIR* d) {
    if (!d) return nullptr;
    if (d->first) {
        d->first = 0;
    } else {
        if (!FindNextFileA(d->handle, &d->data)) return nullptr;
    }
    d->ent.d_type = (d->data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? DT_DIR : DT_REG;
    std::strncpy(d->ent.d_name, d->data.cFileName, MAX_PATH - 1);
    d->ent.d_name[MAX_PATH - 1] = '\0';
    return &d->ent;
}

static inline int closedir(DIR* d) {
    if (!d) return -1;
    if (d->handle != INVALID_HANDLE_VALUE) FindClose(d->handle);
    std::free(d);
    return 0;
}
#endif
