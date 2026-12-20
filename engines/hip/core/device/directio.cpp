/* SPDX-License-Identifier: Apache-2.0
 * Modified 2026 by Hanover Research for native Windows 11 (Win32/HIP) and AMD Strix Halo (gfx1151) support.
 * Upgraded for Strix-Halo-MMAScout Pillar 3: native Win32 4096B-aligned
 * FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED DirectIO + parallel batch NVMe reads.
 */
/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace rad {
namespace {

/* Bounce buffer size; allocated on first misaligned use only. */
constexpr int64_t kBounceBytes = 1 << 20;

int64_t align_down(int64_t v, int64_t a) { return v / a * a; }

void record_dio_read(uint64_t bytes, uint64_t ns) {
    dio_progress.fetch_add(bytes, std::memory_order_relaxed);
    dio_ops_total.fetch_add(1, std::memory_order_relaxed);
    dio_ns_total.fetch_add(ns, std::memory_order_relaxed);
    const int o = rad::engine_owner();
    if (o > 0)
        dio_progress_owner[(unsigned)o % kDioOwnerSlots].fetch_add(bytes,
                                                                   std::memory_order_relaxed);
}

#ifdef _WIN32

struct TlsEvent {
    HANDLE h = nullptr;
    TlsEvent()  { h = CreateEventA(nullptr, TRUE, FALSE, nullptr); }
    ~TlsEvent() { if (h) CloseHandle(h); }
};

HANDLE tls_io_event() {
    thread_local TlsEvent ev;
    if (ev.h) ResetEvent(ev.h);
    return ev.h;
}

int64_t win_pread_some(HANDLE hf, void* dst, int64_t bytes, int64_t off) {
    int64_t done = 0;
    HANDLE ev = tls_io_event();
    if (!ev) return RAD_E_IO;
    while (done < bytes) {
        const int64_t rem = bytes - done;
        const DWORD chunk = (DWORD)std::min<int64_t>(rem, (int64_t)0x40000000); /* 1 GiB max/call */
        OVERLAPPED ov{};
        const uint64_t pos = (uint64_t)(off + done);
        ov.Offset     = (DWORD)(pos & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(pos >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD got = 0;
        BOOL ok = ReadFile(hf, (uint8_t*)dst + done, chunk, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(hf, &ov, &got, TRUE)) {
                    const DWORD e2 = GetLastError();
                    if (e2 == ERROR_HANDLE_EOF) { done += got; break; }
                    return RAD_E_IO;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                done += got;
                break;
            } else {
                return RAD_E_IO;
            }
        }
        if (got == 0) break;
        done += got;
        if (got < chunk) break;
    }
    return done;
}

int win_pread_exact(HANDLE hf, void* dst, int64_t bytes, int64_t off) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t got = win_pread_some(hf, dst, bytes, off);
    const auto t1 = std::chrono::steady_clock::now();
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    record_dio_read((uint64_t)bytes,
                    (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return RAD_OK;
}

int win_pwrite_exact(HANDLE hf, const void* src, int64_t bytes, int64_t off) {
    int64_t done = 0;
    HANDLE ev = tls_io_event();
    if (!ev) return RAD_E_IO;
    while (done < bytes) {
        const int64_t rem = bytes - done;
        const DWORD chunk = (DWORD)std::min<int64_t>(rem, (int64_t)0x40000000);
        OVERLAPPED ov{};
        const uint64_t pos = (uint64_t)(off + done);
        ov.Offset     = (DWORD)(pos & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(pos >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD wrote = 0;
        BOOL ok = WriteFile(hf, (const uint8_t*)src + done, chunk, &wrote, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(hf, &ov, &wrote, TRUE)) return RAD_E_IO;
            } else {
                return RAD_E_IO;
            }
        }
        if (wrote == 0) return RAD_E_IO;
        done += wrote;
    }
    return RAD_OK;
}

#else

/* Reads up to `bytes`, stopping at end of file. Returns the byte count, or a negative error. */
int64_t pread_some(int fd, void* dst, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t r = ::pread(fd, (uint8_t*)dst + done, (size_t)(bytes - done), (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return RAD_E_IO;
        }
        if (r == 0) break;
        done += r;
    }
    return done;
}

int pread_exact(int fd, void* dst, int64_t bytes, int64_t off) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t got = pread_some(fd, dst, bytes, off);
    const auto t1 = std::chrono::steady_clock::now();
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    record_dio_read((uint64_t)bytes,
                    (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return RAD_OK;
}

int pwrite_exact(int fd, const void* src, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t w = ::pwrite(fd, (const uint8_t*)src + done, (size_t)(bytes - done),
                             (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return RAD_E_IO;
        }
        done += w;
    }
    return RAD_OK;
}

#endif

}  /* namespace */

DirectFile::~DirectFile() { close(); }

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_write  = (flags & RAD_DIO_WRITE) != 0;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;

#ifdef _WIN32
    const DWORD access = want_write ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    const DWORD share  = FILE_SHARE_READ | FILE_SHARE_WRITE;
    DWORD disp = OPEN_EXISTING;
    if (flags & RAD_DIO_CREATE) {
        disp = (flags & RAD_DIO_TRUNC) ? CREATE_ALWAYS : OPEN_ALWAYS;
    } else if (flags & RAD_DIO_TRUNC) {
        disp = TRUNCATE_EXISTING;
    }
    const DWORD base_flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    const DWORD attr = want_direct ? (base_flags | FILE_FLAG_NO_BUFFERING) : base_flags;

    HANDLE hf = CreateFileA(path, access, share, nullptr, disp, attr, nullptr);
    if (hf != INVALID_HANDLE_VALUE) {
        hfile_  = hf;
        direct_ = want_direct;
        return RAD_OK;
    }
    const DWORD err = GetLastError();
    if (want_direct && (flags & RAD_DIO_ALLOW_BUFFERED)) {
        hf = CreateFileA(path, access, share, nullptr, disp, base_flags, nullptr);
        if (hf != INVALID_HANDLE_VALUE) {
            hfile_  = hf;
            direct_ = false;
            RAD_WARN("directio: %s refused FILE_FLAG_NO_BUFFERING (win32 err %lu); opened buffered.",
                     path, (unsigned long)err);
            return RAD_OK;
        }
    }
    RAD_ERR("directio: cannot open %s (%s, win32 err %lu)",
            path, want_direct ? "NO_BUFFERING|OVERLAPPED" : "buffered", (unsigned long)err);
    return RAD_E_IO;
#else
    int oflags = want_write ? O_RDWR : O_RDONLY;
    if (flags & RAD_DIO_CREATE) oflags |= O_CREAT;
    if (flags & RAD_DIO_TRUNC)  oflags |= O_TRUNC;

    fd_ = ::open(path, want_direct ? (oflags | O_DIRECT) : oflags, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, oflags, 0600);
            direct_ = false;
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                         "through the page cache, which is a second copy of every byte and evicts "
                         "the weight pool's own pages.", path);
        } else {
            RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                    "filesystem that supports it.", path, std::strerror(errno));
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        RAD_ERR("directio: cannot open %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    return RAD_OK;
#endif
}

int DirectFile::open_named(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;

#ifdef _WIN32
    const DWORD access = GENERIC_READ | GENERIC_WRITE;
    const DWORD share  = FILE_SHARE_READ | FILE_SHARE_WRITE;
    const DWORD base_flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    const DWORD attr = want_direct ? (base_flags | FILE_FLAG_NO_BUFFERING) : base_flags;

    HANDLE hf = CreateFileA(path, access, share, nullptr, CREATE_NEW, attr, nullptr);
    if (hf != INVALID_HANDLE_VALUE) {
        hfile_  = hf;
        direct_ = want_direct;
        return RAD_OK;
    }
    const DWORD err = GetLastError();
    if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
        errno = EEXIST;
        return RAD_E_IO;
    }
    if (want_direct && (flags & RAD_DIO_ALLOW_BUFFERED)) {
        hf = CreateFileA(path, access, share, nullptr, CREATE_NEW, base_flags, nullptr);
        if (hf != INVALID_HANDLE_VALUE) {
            hfile_  = hf;
            direct_ = false;
            return RAD_OK;
        }
    }
    RAD_ERR("directio: cannot create %s (win32 err %lu)", path, (unsigned long)err);
    return RAD_E_IO;
#else
    const int base = O_CREAT | O_EXCL | O_RDWR;
    fd_ = ::open(path, want_direct ? (base | O_DIRECT) : base, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 &&
        (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        const int err = errno;
        ::unlink(path);
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, base, 0600);
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Checkpoint I/O "
                         "will go through the page cache.", path);
        } else {
            RAD_ERR("directio: cannot create %s with O_DIRECT: %s. The checkpoint directory must "
                    "be on a filesystem that supports O_DIRECT.", path, std::strerror(err));
            errno = err;
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        const int err = errno;
        if (err != EEXIST) RAD_ERR("directio: cannot create %s: %s", path, std::strerror(err));
        errno = err;
        return RAD_E_IO;
    }
    return RAD_OK;
#endif
}

void DirectFile::close() {
#ifdef _WIN32
    if (hfile_) CloseHandle((HANDLE)hfile_);
    hfile_ = nullptr;
    _aligned_free(bounce_);
#else
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    std::free(bounce_);
#endif
    direct_ = false;
    bounce_ = nullptr;
    bounce_bytes_ = 0;
}

int64_t DirectFile::size() const {
#ifdef _WIN32
    if (!hfile_) return -1;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx((HANDLE)hfile_, &sz)) return -1;
    return (int64_t)sz.QuadPart;
#else
    if (fd_ < 0) return -1;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return -1;
    return (int64_t)st.st_size;
#endif
}

int DirectFile::bounce_ready() {
    if (bounce_) return RAD_OK;
#ifdef _WIN32
    void* p = _aligned_malloc((size_t)kBounceBytes, (size_t)alignment());
    if (!p) return RAD_E_NOMEM;
#else
    void* p = nullptr;
    if (posix_memalign(&p, (size_t)alignment(), (size_t)kBounceBytes) != 0 || !p)
        return RAD_E_NOMEM;
#endif
    bounce_ = (uint8_t*)p;
    bounce_bytes_ = kBounceBytes;
    return RAD_OK;
}

/* ------------------------------------------------------------------ read */

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    if (!is_open()) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;

    if (aligned) {
#ifdef _WIN32
        return win_pread_exact((HANDLE)hfile_, dst, bytes, off);
#else
        return pread_exact(fd_, dst, bytes, off);
#endif
    }

    RAD_TRY(bounce_ready());

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e <= s) continue;

#ifdef _WIN32
        const int64_t got = win_pread_some((HANDLE)hfile_, bounce_, span, base);
#else
        const int64_t got = pread_some(fd_, bounce_, span, base);
#endif
        if (got < 0) return (int)got;
        if (got < e - base) return RAD_E_IO;
        std::memcpy((uint8_t*)dst + (s - off), bounce_ + (s - base), (size_t)(e - s));
    }
    return RAD_OK;
}

int DirectFile::read_batch(const DirectReadReq* reqs, size_t count) {
    if (!is_open()) return RAD_E_STATE;
    if (count == 0) return RAD_OK;
    if (!reqs) return RAD_E_INVAL;

#ifdef _WIN32
    /* Issue up to 64 overlapped 4096B-aligned NVMe reads in parallel per wave. */
    constexpr size_t kWave = 64;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_bytes = 0;
    const int64_t A = alignment();

    for (size_t base = 0; base < count; base += kWave) {
        const size_t n = std::min(kWave, count - base);
        OVERLAPPED ovs[kWave]{};
        HANDLE     evs[kWave]{};
        bool       pending[kWave]{};
        size_t     n_pending = 0;
        HANDLE     wait_evs[kWave]{};
        int        rc = RAD_OK;

        for (size_t i = 0; i < n; ++i) {
            const DirectReadReq& r = reqs[base + i];
            if (!r.dst || r.off < 0 || r.bytes < 0) { rc = RAD_E_INVAL; break; }
            if (r.bytes == 0) continue;
            const bool aligned = (r.off % A) == 0 && (r.bytes % A) == 0 &&
                                 ((uintptr_t)r.dst % (uintptr_t)A) == 0 && r.bytes <= 0x40000000;
            if (!aligned) {
                rc = read_at(r.dst, r.off, r.bytes);
                if (rc != RAD_OK) break;
                total_bytes += (uint64_t)r.bytes;
                continue;
            }
            evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (!evs[i]) { rc = RAD_E_IO; break; }
            ovs[i].Offset     = (DWORD)((uint64_t)r.off & 0xFFFFFFFFull);
            ovs[i].OffsetHigh = (DWORD)((uint64_t)r.off >> 32);
            ovs[i].hEvent     = evs[i];
            DWORD got = 0;
            BOOL ok = ReadFile((HANDLE)hfile_, r.dst, (DWORD)r.bytes, &got, &ovs[i]);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    pending[i] = true;
                    wait_evs[n_pending++] = evs[i];
                } else {
                    rc = RAD_E_IO;
                    break;
                }
            } else {
                if ((int64_t)got != r.bytes) { rc = RAD_E_IO; break; }
                total_bytes += (uint64_t)got;
            }
        }
        if (n_pending > 0) {
            WaitForMultipleObjects((DWORD)n_pending, wait_evs, TRUE, INFINITE);
            for (size_t i = 0; i < n; ++i) {
                if (!pending[i]) continue;
                DWORD got = 0;
                if (!GetOverlappedResult((HANDLE)hfile_, &ovs[i], &got, FALSE) ||
                    (int64_t)got != reqs[base + i].bytes) {
                    if (rc == RAD_OK) rc = RAD_E_IO;
                } else {
                    total_bytes += (uint64_t)got;
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (evs[i]) CloseHandle(evs[i]);
        }
        if (rc != RAD_OK) return rc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (total_bytes > 0)
        record_dio_read(total_bytes,
                        (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return RAD_OK;
#else
    for (size_t i = 0; i < count; ++i) {
        RAD_TRY(read_at(reqs[i].dst, reqs[i].off, reqs[i].bytes));
    }
    return RAD_OK;
#endif
}

int DirectFile::read_covering(void* dst, int64_t off, int64_t bytes, int64_t need) {
    if (!is_open()) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0 || need < 0 || need > bytes) return RAD_E_INVAL;
    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;
    if (!aligned) return read_at(dst, off, need);
    const auto t0 = std::chrono::steady_clock::now();
#ifdef _WIN32
    const int64_t got = win_pread_some((HANDLE)hfile_, dst, bytes, off);
#else
    const int64_t got = pread_some(fd_, dst, bytes, off);
#endif
    const auto t1 = std::chrono::steady_clock::now();
    if (got < 0) return (int)got;
    if (got > 0)
        record_dio_read((uint64_t)got,
                        (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return got >= need ? RAD_OK : RAD_E_IO;
}

/* ------------------------------------------------------------------ write */

int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
    if (!is_open()) return RAD_E_STATE;
    if (!src || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)src % (uintptr_t)A) == 0;
    if (aligned) {
#ifdef _WIN32
        return win_pwrite_exact((HANDLE)hfile_, src, bytes, off);
#else
        return pwrite_exact(fd_, src, bytes, off);
#endif
    }

    RAD_TRY(bounce_ready());
    const int64_t old_size = size();
    if (old_size < 0) return RAD_E_IO;

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
#ifdef _WIN32
        const int64_t got = win_pread_some((HANDLE)hfile_, bounce_, span, base);
#else
        const int64_t got = pread_some(fd_, bounce_, span, base);
#endif
        if (got < 0) return (int)got;
        if (got < span) std::memset(bounce_ + got, 0, (size_t)(span - got));

        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e > s)
            std::memcpy(bounce_ + (s - base), (const uint8_t*)src + (s - off), (size_t)(e - s));
#ifdef _WIN32
        RAD_TRY(win_pwrite_exact((HANDLE)hfile_, bounce_, span, base));
#else
        RAD_TRY(pwrite_exact(fd_, bounce_, span, base));
#endif
    }

    const int64_t want = std::max(old_size, off + bytes);
    if (size() > want) {
#ifdef _WIN32
        LARGE_INTEGER li{};
        li.QuadPart = want;
        if (!SetFilePointerEx((HANDLE)hfile_, li, nullptr, FILE_BEGIN) ||
            !SetEndOfFile((HANDLE)hfile_))
            return RAD_E_IO;
#else
        if (::ftruncate(fd_, (off_t)want) != 0) return RAD_E_IO;
#endif
    }
    return RAD_OK;
}

}  /* namespace rad */
