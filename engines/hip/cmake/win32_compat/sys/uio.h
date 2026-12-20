/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#ifndef _WIN32
#include_next <sys/uio.h>
#else
#include <unistd.h>
struct iovec {
    void*  iov_base;
    size_t iov_len;
};
static inline ssize_t preadv(int fd, const struct iovec* iov, int iovcnt, int64_t offset) {
    ssize_t total = 0;
    for (int i = 0; i < iovcnt; ++i) {
        ssize_t n = pread(fd, iov[i].iov_base, iov[i].iov_len, offset + total);
        if (n < 0) return total ? total : -1;
        total += n;
        if ((size_t)n < iov[i].iov_len) break;
    }
    return total;
}
#endif
