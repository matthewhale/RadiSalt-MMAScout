/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <stdint.h>
#include <sys/statvfs.h>

#define TMPFS_MAGIC 0x01021994
struct statfs {
    uint64_t f_type;
    uint64_t f_bsize;
    uint64_t f_blocks;
    uint64_t f_bfree;
    uint64_t f_bavail;
};
static inline int statfs(const char* path, struct statfs* buf) {
    struct statvfs v{};
    if (statvfs(path, &v) != 0) return -1;
    buf->f_type = 0;
    buf->f_bsize = v.f_bsize;
    buf->f_blocks = v.f_blocks;
    buf->f_bfree = v.f_bfree;
    buf->f_bavail = v.f_bavail;
    return 0;
}
static inline int fstatfs(int, struct statfs* buf) {
    if (buf) { buf->f_type = 0; buf->f_bsize = 4096; buf->f_blocks = 0; buf->f_bfree = 0; buf->f_bavail = 0; }
    return 0;
}
