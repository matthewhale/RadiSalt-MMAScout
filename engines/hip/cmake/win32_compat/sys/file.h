/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <windows.h>
#include <io.h>

#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8

static inline int flock(int fd, int op) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED ov{};
    if (op & LOCK_UN) {
        return UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov) ? 0 : -1;
    }
    DWORD flags = 0;
    if (op & LOCK_EX) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (op & LOCK_NB) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    return LockFileEx(h, flags, 0, MAXDWORD, MAXDWORD, &ov) ? 0 : -1;
}
