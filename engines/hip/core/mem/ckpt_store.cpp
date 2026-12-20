/* SPDX-License-Identifier: Apache-2.0
 * Modified 2026 by Hanover Research for native Windows 11 (Win32/HIP) and AMD Strix Halo (gfx1151) support.
 */
/* ckpt_store.cpp -- see ckpt_store.h. */
#include "mem/ckpt_store.h"

namespace rad {

CheckpointStore::~CheckpointStore() { close(); }

int CheckpointStore::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    return arena_.open(slot_bytes, cap_bytes);
}

void CheckpointStore::close() {
    arena_.close();
}

}  /* namespace rad */
