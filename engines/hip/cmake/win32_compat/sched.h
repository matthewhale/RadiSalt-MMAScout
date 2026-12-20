/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <windows.h>
#include <pthread.h>

static inline int sched_yield(void) {
    SwitchToThread();
    return 0;
}
static inline int sched_getcpu(void) {
    return (int)GetCurrentProcessorNumber();
}
