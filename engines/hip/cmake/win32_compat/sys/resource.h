/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <stdint.h>

#ifndef RLIM_INFINITY
#define RLIM_INFINITY (~0ULL)
#endif
#define RLIMIT_NOFILE 7
#define RLIMIT_MEMLOCK 8
#define RLIMIT_AS 9

typedef uint64_t rlim_t;
struct rlimit {
    rlim_t rlim_cur;
    rlim_t rlim_max;
};

static inline int getrlimit(int, struct rlimit* rl) {
    if (rl) { rl->rlim_cur = RLIM_INFINITY; rl->rlim_max = RLIM_INFINITY; }
    return 0;
}
static inline int setrlimit(int, const struct rlimit*) { return 0; }
