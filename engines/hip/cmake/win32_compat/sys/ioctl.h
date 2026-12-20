/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
#pragma once
#include <windows.h>

#define TIOCGWINSZ 0x5413

struct winsize {
    unsigned short ws_row;
    unsigned short ws_col;
    unsigned short ws_xpixel;
    unsigned short ws_ypixel;
};

static inline int ioctl(int fd, unsigned long req, ...) {
    if (req == TIOCGWINSZ) {
        va_list ap;
        va_start(ap, req);
        struct winsize* ws = va_arg(ap, struct winsize*);
        va_end(ap);
        HANDLE h = GetStdHandle(fd == 2 ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
        CONSOLE_SCREEN_BUFFER_INFO csbi{};
        if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &csbi)) {
            ws->ws_col = (unsigned short)(csbi.srWindow.Right - csbi.srWindow.Left + 1);
            ws->ws_row = (unsigned short)(csbi.srWindow.Bottom - csbi.srWindow.Top + 1);
            ws->ws_xpixel = 0;
            ws->ws_ypixel = 0;
            return 0;
        }
        ws->ws_col = 120;
        ws->ws_row = 40;
        return 0;
    }
    return -1;
}
