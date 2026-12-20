/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <windows.h>
#include <stdint.h>

static inline unsigned int major(uint64_t dev) { return (unsigned int)((dev >> 8) & 0xff); }
static inline unsigned int minor(uint64_t dev) { return (unsigned int)(dev & 0xff); }
static inline uint64_t makedev(unsigned int maj, unsigned int min) { return ((uint64_t)maj << 8) | min; }
