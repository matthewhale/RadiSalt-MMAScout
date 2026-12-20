/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Hanover Research
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 */
/* hip_win32.cpp -- Native Windows pure-HIP device backend for Radiance.
 *
 * Replaces Linux's HSA/KFD AQL packet backend (aql.cpp) on Windows with standard
 * HIP Runtime API calls against AMD's amdhip64_7.dll (TheRock ROCm 10.1), while
 * reusing aql_blit.hip kernels for ranged and dtype-converting copies.
 */
#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP

#include "device.h"
#include "aql.h"
#include "cvt.h"
#include "../rad_internal.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

namespace aql {
static std::atomic<bool> g_prof{false};
void stamps_at_exit() {}
void set_profiling_enabled(bool on) { g_prof.store(on, std::memory_order_relaxed); }
bool profiling_enabled() { return g_prof.load(std::memory_order_relaxed); }
bool ride_reusable(void*) { return false; }
int64_t signals_made() { return 0; }
int chain_probe(void*, unsigned*, unsigned*, unsigned, unsigned) { return RAD_E_UNSUPPORTED; }
int chain_marks(void*, unsigned*, unsigned) { return RAD_E_UNSUPPORTED; }
int chain_asks(void*, const void*, void*, uint64_t, unsigned*, unsigned) { return RAD_E_UNSUPPORTED; }
int chains(void*) { return 0; }
bool chain_env_off() { return true; }
const char* chain_blocked_why() { return "Windows pure-HIP backend (no Linux HSA/AQL)"; }
}  // namespace aql

size_t aql_code_registered(void) { return 0; }
int aql_vmem_device_of(const void*, int*) { return -1; }

namespace {

int w_fail(hipError_t e, const char* who) {
    device_set_error("%s: %s (%s)", who, hipGetErrorString(e), hipGetErrorName(e));
    switch (e) {
        case hipErrorOutOfMemory:   return RAD_E_NOMEM;
        case hipErrorInvalidValue:
        case hipErrorInvalidDevice:
        case hipErrorInvalidHandle: return RAD_E_INVAL;
        case hipErrorNotSupported:  return RAD_E_UNSUPPORTED;
        default:                    return RAD_E_DEVICE;
    }
}

#define W_TRY(call) do { hipError_t _e = (call); if (_e != hipSuccess) return w_fail(_e, #call); } while (0)

void* w_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    void* p = nullptr;
    hipError_t e = hipSuccess;
    switch (kind) {
        case RAD_MEM_DEVICE:
            e = hipMalloc(&p, (size_t)bytes);
            break;
        case RAD_MEM_HOST_PINNED:
            e = hipHostMalloc(&p, (size_t)bytes, hipHostMallocDefault);
            break;
        case RAD_MEM_HOST_MAPPED:
            e = hipHostMalloc(&p, (size_t)bytes, hipHostMallocMapped);
            break;
        case RAD_MEM_HOST:
            p = _aligned_malloc((size_t)((bytes + 4095) / 4096 * 4096), 4096);
            if (!p) e = hipErrorOutOfMemory;
            break;
        default:
            device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
            return nullptr;
    }
    if (e != hipSuccess || !p) {
        w_fail(e == hipSuccess ? hipErrorOutOfMemory : e, "rad_dev_alloc");
        return nullptr;
    }
    return p;
}

void w_free(void* p, int kind) {
    if (!p) return;
    switch (kind) {
        case RAD_MEM_DEVICE:
            (void)hipFree(p);
            break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            (void)hipHostFree(p);
            break;
        case RAD_MEM_HOST:
            _aligned_free(p);
            break;
        default:
            break;
    }
}

int w_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    hipStream_t s = nullptr;
    if (high_priority) {
        int lo = 0, hi = 0;
        if (hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess && hi != lo) {
            W_TRY(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi));
            *out = (RadStream)s;
            return RAD_OK;
        }
    }
    W_TRY(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    *out = (RadStream)s;
    return RAD_OK;
}

void w_stream_destroy(RadStream s) {
    if (s) (void)hipStreamDestroy((hipStream_t)s);
}

int w_stream_sync(RadStream s) {
    W_TRY(hipStreamSynchronize((hipStream_t)s));
    return RAD_OK;
}

int w_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    hipEvent_t e = nullptr;
    unsigned hflags = hipEventDefault;
    if (!(flags & RAD_EVENT_HOST_WAIT)) {
        /* Still allow timing/query; disable timing only if neither host wait nor profiling. */
        hflags = aql::profiling_enabled() ? hipEventDefault : hipEventDisableTiming;
    }
    W_TRY(hipEventCreateWithFlags(&e, hflags));
    *out = (RadEvent)e;
    return RAD_OK;
}

void w_event_destroy(RadEvent e) {
    if (e) (void)hipEventDestroy((hipEvent_t)e);
}

int w_event_record(RadEvent e, RadStream s) {
    W_TRY(hipEventRecord((hipEvent_t)e, (hipStream_t)s));
    return RAD_OK;
}

int w_event_wait(RadStream s, RadEvent e) {
    W_TRY(hipStreamWaitEvent((hipStream_t)s, (hipEvent_t)e, 0));
    return RAD_OK;
}

int w_event_query(RadEvent e) {
    hipError_t r = hipEventQuery((hipEvent_t)e);
    if (r == hipSuccess) return 1;
    if (r == hipErrorNotReady) return 0;
    return w_fail(r, "hipEventQuery");
}

int w_event_sync(RadEvent e) {
    W_TRY(hipEventSynchronize((hipEvent_t)e));
    return RAD_OK;
}

int w_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!out) return RAD_E_INVAL;
    float ms = 0.0f;
    W_TRY(hipEventElapsedTime(&ms, (hipEvent_t)a, (hipEvent_t)b));
    *out = ms;
    return RAD_OK;
}

void w_host_wrote(void) {
    /* Standard HIP runtime launches carry system-scope visibility automatically. */
}

int w_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    if (bytes <= 0) return RAD_OK;
    W_TRY(hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyDefault, (hipStream_t)s));
    return RAD_OK;
}

int w_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    if (width <= 0 || height <= 0) return RAD_OK;
    W_TRY(hipMemcpy2DAsync(dst, (size_t)dpitch, src, (size_t)spitch,
                           (size_t)width, (size_t)height, hipMemcpyDefault, (hipStream_t)s));
    return RAD_OK;
}

int w_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (bytes <= 0) return RAD_OK;
    W_TRY(hipMemsetAsync(dst, value, (size_t)bytes, (hipStream_t)s));
    return RAD_OK;
}

int w_memcpy_ranges_async(void* dst, const void* src, int64_t prefix,
                          const RadCopyRange* ranges, int n, RadStream s) {
    if (prefix <= 0 && n <= 0) return RAD_OK;
    int rc = rad_aql_blit_ranges(dst, src, (uint64_t)prefix, ranges, n, (void*)s);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

int w_memcpy_list_async(const RadCopySeg* segs, int n, unsigned, RadStream s) {
    for (int i = 0; i < n; ++i) {
        if (segs[i].bytes <= 0) continue;
        W_TRY(hipMemcpyAsync(segs[i].dst, segs[i].src, (size_t)segs[i].bytes,
                             hipMemcpyDefault, (hipStream_t)s));
    }
    return RAD_OK;
}

int w_link_hold(RadStream, int) { return 0; }
void* w_link_gate(RadStream) { return nullptr; }

size_t w_code_mark(void) { return 0; }
int w_code_runs(size_t, size_t, int, char*, int) { return 1; }

/* ---- Windows HIP Graph recorded-pass tape (replaces Linux HSA/AQL packet tapes) ----
 * Each contiguous GPU stretch between host ops is captured via hipStreamBeginCapture,
 * instantiated to a hipGraphExec_t, launched immediately during recording so the recording
 * pass produces real outputs, and replayed via a single hipGraphLaunch per stretch. */
struct WinTapeStretch {
    hipGraphExec_t exec  = nullptr;
    size_t         nodes = 0;
};

struct WinTape {
    hipStream_t                 stream      = nullptr;
    std::vector<WinTapeStretch> stretches;
    bool                        capturing   = false;
    int                         pause_depth = 0;
    std::string                 bad;
};

thread_local hipStream_t t_win_tape_stream = nullptr;
thread_local WinTape*    t_win_tape        = nullptr;

bool win_hipgraph_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("RADIANCE_WIN32_HIPGRAPH");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

void win_tape_free(WinTape* t) {
    if (!t) return;
    if (t->stream) (void)hipStreamSynchronize(t->stream);
    for (WinTapeStretch& s : t->stretches) {
        if (s.exec) (void)hipGraphExecDestroy(s.exec);
    }
    delete t;
}

void win_tape_flush(WinTape* t) {
    if (!t || !t->capturing) return;
    t->capturing = false;
    hipGraph_t g = nullptr;
    hipError_t e = hipStreamEndCapture(t->stream, &g);
    if (e != hipSuccess || !g) {
        if (g) (void)hipGraphDestroy(g);
        if (t->bad.empty()) {
            t->bad = std::string("hipStreamEndCapture failed: ") + hipGetErrorString(e);
        }
        return;
    }
    size_t num_nodes = 0;
    (void)hipGraphGetNodes(g, nullptr, &num_nodes);
    if (num_nodes == 0) {
        (void)hipGraphDestroy(g);
        return;
    }
    hipGraphExec_t exec = nullptr;
    e = hipGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    /* ROCm 10.1 leaves the null stream fence dirty after hipGraphInstantiate; clear it. */
    (void)hipStreamQuery(nullptr);
    (void)hipGraphDestroy(g);
    if (e != hipSuccess || !exec) {
        if (exec) (void)hipGraphExecDestroy(exec);
        if (t->bad.empty()) {
            t->bad = std::string("hipGraphInstantiate failed: ") + hipGetErrorString(e);
        }
        return;
    }
    e = hipGraphLaunch(exec, t->stream);
    if (e != hipSuccess) {
        (void)hipGraphExecDestroy(exec);
        if (t->bad.empty()) {
            t->bad = std::string("hipGraphLaunch (record) failed: ") + hipGetErrorString(e);
        }
        return;
    }
    t->stretches.push_back({exec, num_nodes});
}

void win_tape_resume(WinTape* t) {
    if (!t || t->capturing || t->pause_depth > 0 || !t->bad.empty()) return;
    hipError_t e = hipStreamBeginCapture(t->stream, hipStreamCaptureModeThreadLocal);
    if (e != hipSuccess) {
        t->bad = std::string("hipStreamBeginCapture failed: ") + hipGetErrorString(e);
        return;
    }
    t->capturing = true;
}

int w_tape_begin(void) {
    if (!win_hipgraph_enabled() || !t_win_tape_stream) return RAD_E_UNSUPPORTED;
    if (t_win_tape) {
        device_set_error("win32 hipGraph tape: capture already open on this thread");
        return RAD_E_STATE;
    }
    t_win_tape = new (std::nothrow) WinTape();
    if (!t_win_tape) return RAD_E_NOMEM;
    t_win_tape->stream = t_win_tape_stream;
    win_tape_resume(t_win_tape);
    if (!t_win_tape->bad.empty()) {
        device_set_error("%s", t_win_tape->bad.c_str());
        delete t_win_tape;
        t_win_tape = nullptr;
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int w_tape_mark(void) {
    return t_win_tape ? (int)t_win_tape->stretches.size() : RAD_E_STATE;
}

void w_tape_pause(int on) {
    if (!t_win_tape) return;
    if (on) {
        if (t_win_tape->pause_depth == 0) win_tape_flush(t_win_tape);
        ++t_win_tape->pause_depth;
    } else if (t_win_tape->pause_depth > 0) {
        --t_win_tape->pause_depth;
        if (t_win_tape->pause_depth == 0) win_tape_resume(t_win_tape);
    }
}

RadTape w_tape_end(int keep) {
    WinTape* t = t_win_tape;
    t_win_tape = nullptr;
    if (!t) return nullptr;
    if (t->capturing) win_tape_flush(t);
    if (!keep || !t->bad.empty()) {
        if (keep && !t->bad.empty()) device_set_error("%s", t->bad.c_str());
        win_tape_free(t);
        return nullptr;
    }
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 3) {
        size_t total_nodes = 0;
        for (const auto& s : t->stretches) total_nodes += s.nodes;
        RAD_INFO("win32 hipGraph tape captured: %zu stretch(es), %zu GPU graph node(s)",
                 t->stretches.size(), total_nodes);
    }
    return (RadTape)t;
}

int w_tape_len(RadTape rt) {
    const WinTape* t = (const WinTape*)rt;
    return t ? (int)t->stretches.size() : RAD_E_INVAL;
}

int w_tape_play(RadTape rt, int from, int to) {
    WinTape* t = (WinTape*)rt;
    if (!t || from < 0 || to < from || to > (int)t->stretches.size()) return RAD_E_INVAL;
    for (int i = from; i < to; ++i) {
        if (t->stretches[(size_t)i].exec) {
            W_TRY(hipGraphLaunch(t->stretches[(size_t)i].exec, t->stream));
        }
    }
    return RAD_OK;
}

int w_tape_diff(RadTape ra, RadTape rb, char* why, int cap) {
    const WinTape* a = (const WinTape*)ra;
    const WinTape* b = (const WinTape*)rb;
    if (!a || !b) return 0;
    if (a->stretches.size() != b->stretches.size()) {
        if (why && cap > 0)
            std::snprintf(why, (size_t)cap, "%zu HIP graph stretches vs %zu",
                          a->stretches.size(), b->stretches.size());
        return 0;
    }
    for (size_t i = 0; i < a->stretches.size(); ++i) {
        if (a->stretches[i].nodes != b->stretches[i].nodes) {
            if (why && cap > 0)
                std::snprintf(why, (size_t)cap, "stretch %zu: %zu nodes vs %zu",
                              i, a->stretches[i].nodes, b->stretches[i].nodes);
            return (int)i;
        }
    }
    return -1;
}

void w_tape_destroy(RadTape rt) {
    win_tape_free((WinTape*)rt);
}

int w_tape_record(RadTape rt, int i, int* kind, uint32_t* queue) {
    const WinTape* t = (const WinTape*)rt;
    if (!t || i < 0 || i >= (int)t->stretches.size()) return RAD_E_INVAL;
    /* Report as non-dispatch barrier so haz_mark skips AQL barrier-bit edits; HIP Graph manages deps. */
    if (kind) *kind = 1;
    if (queue) *queue = 0;
    return RAD_OK;
}

int w_tape_set_overlap(RadTape, int, int) { return RAD_OK; }

DeviceBackend g_hip_win32 = {};
std::once_flag g_hip_win32_once;

}  // namespace

void win32_tape_set_stream(RadStream s) {
    t_win_tape_stream = (hipStream_t)s;
}

void win32_tape_cut(void) {
    if (t_win_tape && t_win_tape->capturing) {
        win_tape_flush(t_win_tape);
    }
}

const DeviceBackend* aql_backend_if_present(void) {
    const DeviceBackend* base = hip_backend_if_present();
    if (!base) return nullptr;
    std::call_once(g_hip_win32_once, [base]() {
        g_hip_win32 = *base;
        g_hip_win32.name                = "hip-win32";
        g_hip_win32.alloc               = w_alloc;
        g_hip_win32.free                = w_free;
        g_hip_win32.stream_create       = w_stream_create;
        g_hip_win32.stream_destroy      = w_stream_destroy;
        g_hip_win32.stream_sync         = w_stream_sync;
        g_hip_win32.event_create        = w_event_create;
        g_hip_win32.event_destroy       = w_event_destroy;
        g_hip_win32.event_record        = w_event_record;
        g_hip_win32.event_wait          = w_event_wait;
        g_hip_win32.event_query         = w_event_query;
        g_hip_win32.event_sync          = w_event_sync;
        g_hip_win32.event_elapsed_ms    = w_event_elapsed_ms;
        g_hip_win32.host_wrote          = w_host_wrote;
        g_hip_win32.memcpy_async        = w_memcpy_async;
        g_hip_win32.memcpy_2d_async     = w_memcpy_2d_async;
        g_hip_win32.memset_async        = w_memset_async;
        g_hip_win32.memcpy_ranges_async = w_memcpy_ranges_async;
        g_hip_win32.memcpy_list_async   = w_memcpy_list_async;
        g_hip_win32.link_hold           = w_link_hold;
        g_hip_win32.link_gate           = w_link_gate;
        g_hip_win32.tape_begin          = w_tape_begin;
        g_hip_win32.tape_mark           = w_tape_mark;
        g_hip_win32.tape_pause          = w_tape_pause;
        g_hip_win32.tape_end            = w_tape_end;
        g_hip_win32.tape_len            = w_tape_len;
        g_hip_win32.tape_play           = w_tape_play;
        g_hip_win32.tape_diff           = w_tape_diff;
        g_hip_win32.tape_destroy        = w_tape_destroy;
        g_hip_win32.tape_record         = w_tape_record;
        g_hip_win32.tape_set_overlap    = w_tape_set_overlap;
        g_hip_win32.code_mark           = w_code_mark;
        g_hip_win32.code_runs           = w_code_runs;
    });
    return &g_hip_win32;
}

}  // namespace rad

#endif /* _WIN32 && RAD_HAVE_HIP */
