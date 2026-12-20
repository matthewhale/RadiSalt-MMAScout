/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#ifndef _WIN32
#include_next <strings.h>
#else
#include <cstring>
#include <intrin.h>
static inline int strcasecmp(const char* a, const char* b) { return _stricmp(a, b); }
static inline int strncasecmp(const char* a, const char* b, size_t n) { return _strnicmp(a, b, n); }
#endif
