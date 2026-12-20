// Copyright (c) 2026 FlopSter Studios (MIT License)
#include "radisalt/commands.hpp"
#include "radisalt/catalog.hpp"
#include "radisalt/inspect.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace radisalt {

namespace {

std::string run_capture(const std::string& cmd) {
#ifdef _WIN32
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) return {};
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
#ifdef _WIN32
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    for (size_t i = 0; i < suffix.size(); ++i) {
        char a = static_cast<char>(std::tolower(static_cast<unsigned char>(s[s.size() - suffix.size() + i])));
        char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[i])));
        if (a != b) return false;
    }
    return true;
}

std::string quote_arg(const std::string& s) {
    if (s.find(' ') == std::string::npos) return s;
    return "\"" + s + "\"";
}

double bytes_to_gib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::string find_existing_path(const std::vector<fs::path>& candidates) {
    std::error_code ec;
    for (const auto& p : candidates) {
        if (fs::exists(p, ec)) return p.string();
    }
    return {};
}

}  // namespace

std::string find_repo_root(const std::string& argv0) {
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int i = 0; i < 6 && !cur.empty(); ++i) {
        if (fs::exists(cur / "models" / "catalog.json", ec)) {
            return cur.string();
        }
        if (cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    if (!argv0.empty()) {
        fs::path exe = fs::weakly_canonical(fs::path(argv0), ec).parent_path();
        for (int i = 0; i < 6 && !exe.empty(); ++i) {
            if (fs::exists(exe / "models" / "catalog.json", ec)) {
                return exe.string();
            }
            if (exe == exe.parent_path()) break;
            exe = exe.parent_path();
        }
    }
    return fs::current_path(ec).string();
}

int cmd_doctor(const std::string& repo_root) {
    std::cout << "RadiSalt-MMAScout v" << kVersion << " — Hardware & Engine Doctor\n";
    std::cout << "Repo root: " << repo_root << "\n\n";

    // 1. System RAM
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        std::cout << "[RAM]    Total: " << std::fixed << std::setprecision(2)
                  << bytes_to_gib(mem.ullTotalPhys) << " GiB | Free: "
                  << bytes_to_gib(mem.ullAvailPhys) << " GiB\n";
    }
#endif

    // 2. NVIDIA CUDA GPUs
    std::string nv = run_capture("nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>NUL");
    if (!nv.empty()) {
        std::cout << "[CUDA]   Detected NVIDIA GPU(s):\n";
        std::istringstream iss(nv);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty()) std::cout << "           - " << line << "\n";
        }
    } else {
        std::cout << "[CUDA]   No NVIDIA GPU reported by nvidia-smi\n";
    }

    // 3. AMD / Video Controllers
#ifdef _WIN32
    std::string gpus = run_capture(
        "powershell -NoProfile -Command \"Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon' } | ForEach-Object { $_.Name }\" 2>NUL");
    if (!gpus.empty()) {
        std::cout << "[HIP]    Detected AMD GPU(s):\n";
        std::istringstream iss(gpus);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty()) std::cout << "           - " << line << "\n";
        }
    } else {
        std::cout << "[HIP]    No AMD GPU detected via WMI (CPU AVX backend still available)\n";
    }
#endif

    // 4. Toolchains
    std::string py = run_capture("python --version 2>&1");
    std::string cm = run_capture("cmake --version 2>&1");
    if (auto nl = cm.find('\n'); nl != std::string::npos) cm = cm.substr(0, nl);
    std::cout << "[TOOLS]  Python: " << (py.empty() ? "not found" : py) << "\n";
    std::cout << "[TOOLS]  CMake:  " << (cm.empty() ? "not found" : cm) << "\n\n";

    // 5. Engine binaries
    const fs::path root(repo_root);
    const std::string basalt_bin = find_existing_path({
        root / "engines" / "cuda" / "bin" / "basalt.exe",
        root / "engines" / "cuda" / "build" / "Release" / "basalt.exe",
        root / "engines" / "cuda" / "bin" / "basalt",
    });
    const std::string rad_bin = find_existing_path({
        root / "engines" / "hip" / "build" / "bin" / "radiance.exe",
        root / "engines" / "hip" / "build" / "bin" / "radiance",
    });
    const std::string rad_conv = find_existing_path({
        root / "engines" / "hip" / "build" / "bin" / "rad-convert.exe",
        root / "engines" / "hip" / "build" / "bin" / "rad-convert",
    });

    std::cout << "[ENGINE] CUDA (Basalt):      "
              << (basalt_bin.empty() ? "source present (not built yet -> cmake --workflow --preset release in engines/cuda)" : basalt_bin)
              << "\n";
    std::cout << "[ENGINE] HIP  (Radiance):    "
              << (rad_bin.empty() ? "source present (not built yet -> scripts/build-win.ps1 in engines/hip)" : rad_bin)
              << "\n";
    std::cout << "[ENGINE] HIP  (rad-convert): "
              << (rad_conv.empty() ? "source present (built with engines/hip)" : rad_conv)
              << "\n";
    return 0;
}

int cmd_inspect(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Usage: radisalt inspect <path-to-.basalt|.rad|.scout>\n";
        return 1;
    }
    const InspectResult r = inspect_model_file(args[0]);
    if (!r.ok()) {
        std::cerr << "Inspect failed: " << r.error << "\n";
        return 1;
    }

    std::cout << "File:          " << r.path << "\n";
    std::cout << "Container:     " << container_kind_name(r.kind) << "\n";
    std::cout << "Format Ver:    " << r.format_version << "\n";
    std::cout << "Disk Size:     " << std::fixed << std::setprecision(2)
              << bytes_to_gib(r.disk_bytes) << " GiB (" << r.disk_bytes << " bytes)\n";

    if (r.kind == ContainerKind::Basalt) {
        const uint32_t total_parts = 1u + static_cast<uint32_t>(r.basalt_extra_parts);
        std::cout << "Part:          " << (static_cast<uint32_t>(r.basalt_part) + 1u)
                  << " of " << total_parts << "\n";
        std::cout << "Sections (" << r.basalt_sections.size() << "):\n";
        for (const auto& s : r.basalt_sections) {
            std::cout << "  - " << std::left << std::setw(24) << s.name
                      << std::right << std::setw(10) << std::fixed << std::setprecision(2)
                      << bytes_to_gib(s.bytes) << " GiB"
                      << "  (part " << static_cast<int>(s.part) + 1 << ", off " << s.offset << ")\n";
        }
    } else if (r.kind == ContainerKind::Rad2) {
        if (!r.rad_arch_id.empty())    std::cout << "Architecture:  " << r.rad_arch_id << "\n";
        if (!r.rad_model_name.empty()) std::cout << "Model Name:    " << r.rad_model_name << "\n";
        if (!r.rad_quant.empty())      std::cout << "Quant:         " << r.rad_quant << "\n";
        if (!r.rad_created_by.empty()) std::cout << "Created By:    " << r.rad_created_by << "\n";
        std::cout << "Entries:       " << r.rad_dir_count
                  << " | Planes: " << r.rad_plane_count
                  << " | Encodings: " << r.rad_enc_count << "\n";
        std::cout << "Weight Data:   " << std::fixed << std::setprecision(2)
                  << bytes_to_gib(r.rad_data_bytes) << " GiB\n";
    } else if (r.kind == ContainerKind::Scout) {
        std::cout << "Map Format:    basalt-scout-v1 (PyTorch archive with NVMe BF16 offsets + FP4 scout tensors)\n";
    }
    return 0;
}

int cmd_catalog(const std::string& repo_root, const std::vector<std::string>& args) {
    std::string backend_filter = "all";
    bool verify_local = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--backend" && i + 1 < args.size()) {
            backend_filter = args[++i];
        } else if (args[i] == "--verify-local") {
            verify_local = true;
        }
    }

    Catalog cat;
    std::string err;
    const std::string path = (fs::path(repo_root) / "models" / "catalog.json").string();
    if (!load_catalog(path, cat, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    std::cout << cat.project << " v" << cat.version << " — Model Pack Catalog\n\n";
    for (const auto& p : cat.packs) {
        if (backend_filter != "all" && p.backend != backend_filter) continue;
        std::cout << "[" << p.id << "]  (" << p.backend << " / " << p.format << ", "
                  << std::fixed << std::setprecision(2) << p.size_gib << " GiB)\n";
        std::cout << "  Name:      " << p.name << "\n";
        std::cout << "  Precision: " << p.precision << "\n";
        std::cout << "  Hardware:  " << p.hardware << "\n";
        std::cout << "  Scores:    " << p.verified_scores << "\n";
        if (verify_local && !p.default_local_path.empty()) {
            std::error_code ec;
            if (fs::exists(p.default_local_path, ec)) {
                auto sz = fs::file_size(p.default_local_path, ec);
                std::cout << "  Local:     FOUND (" << std::fixed << std::setprecision(2)
                          << bytes_to_gib(sz) << " GiB) -> " << p.default_local_path << "\n";
            } else {
                std::cout << "  Local:     not on this machine (" << p.default_local_path << ")\n";
            }
        }
        std::cout << "\n";
    }
    return 0;
}

int cmd_convert(const std::string& repo_root, const std::vector<std::string>& args) {
    std::string pack_id, target, model_dir, out_path, draft_dir, splice_base, mxfp8_layers;
    bool dry_run = false;
    bool sparse24 = false;

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--pack" && i + 1 < args.size()) pack_id = args[++i];
        else if (a == "--target" && i + 1 < args.size()) target = args[++i];
        else if (a == "--model" && i + 1 < args.size()) model_dir = args[++i];
        else if (a == "--out" && i + 1 < args.size()) out_path = args[++i];
        else if (a == "--draft-model" && i + 1 < args.size()) draft_dir = args[++i];
        else if (a == "--splice" && i + 1 < args.size()) splice_base = args[++i];
        else if (a == "--experts-mxfp8" && i + 1 < args.size()) mxfp8_layers = args[++i];
        else if (a == "--sparse24") sparse24 = true;
        else if (a == "--dry-run") dry_run = true;
    }

    if (!pack_id.empty()) {
        Catalog cat;
        std::string err;
        if (!load_catalog((fs::path(repo_root) / "models" / "catalog.json").string(), cat, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        const CatalogPack* p = find_pack(cat, pack_id);
        if (!p) {
            std::cerr << "Unknown catalog pack id: " << pack_id << "\n";
            return 1;
        }
        if (target.empty()) target = p->backend;
    }

    if (target.empty() || model_dir.empty() || out_path.empty()) {
        std::cerr << "Usage: radisalt convert (--pack <id> | --target cuda|hip|scout) "
                     "--model <HF_DIR> --out <OUT_FILE> [--draft-model <DIR>] "
                     "[--splice <BASE.basalt> --experts-mxfp8 0,1,38,39] [--sparse24] [--dry-run]\n";
        return 1;
    }

    const fs::path root(repo_root);
    std::ostringstream cmd;
    if (target == "cuda") {
        const fs::path script = root / "engines" / "cuda" / "tools" / "convert" / "convert.py";
        cmd << "python -u " << quote_arg(script.string());
        if (!splice_base.empty()) {
            cmd << " --splice " << quote_arg(splice_base);
        }
        cmd << " --checkpoint " << quote_arg(model_dir);
        if (!mxfp8_layers.empty()) {
            cmd << " --experts-mxfp8 " << mxfp8_layers;
        }
        cmd << " --out " << quote_arg(out_path) << " --force";
    } else if (target == "hip") {
        const fs::path rad_conv = root / "engines" / "hip" / "build" / "bin" / "rad-convert.exe";
        const fs::path r1 = root / "engines" / "hip" / "data" / "recipes" / "qwen4-35b-a3b-df2.recipe";
        const fs::path r2 = root / "engines" / "hip" / "data" / "recipes" / "qwen4-35b-a3b-mmascout-df2.recipe";
        cmd << quote_arg(rad_conv.string()) << " " << quote_arg(model_dir);
        if (!draft_dir.empty()) {
            cmd << " --draft-model " << quote_arg(draft_dir);
        }
        cmd << " --recipe " << quote_arg(r1.string())
            << " --recipe " << quote_arg(r2.string())
            << " -o " << quote_arg(out_path);
    } else if (target == "scout") {
        const fs::path script = root / "engines" / "cuda" / "tools" / "convert" / "scout_map.py";
        cmd << "python -u " << quote_arg(script.string())
            << " --model " << quote_arg(model_dir)
            << " --out " << quote_arg(out_path);
        if (sparse24) cmd << " --sparse24";
        cmd << " --keep-bookend-bf16";
    } else {
        std::cerr << "Unknown target: " << target << " (expected cuda, hip, or scout)\n";
        return 1;
    }

    std::cout << "[radisalt convert] target=" << target << "\n";
    std::cout << "  cmd: " << cmd.str() << "\n";
    if (dry_run) return 0;
    return std::system(cmd.str().c_str());
}

int cmd_serve(const std::string& repo_root, const std::vector<std::string>& args) {
    std::string model_path, backend = "auto", kv = "auto";
    int port = 8080;
    int max_context = 262144;
    int scout_k = 7;
    std::string vram_cap;
    bool dry_run = false;

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--model" && i + 1 < args.size()) model_path = args[++i];
        else if (a == "--backend" && i + 1 < args.size()) backend = args[++i];
        else if (a == "--port" && i + 1 < args.size()) port = std::atoi(args[++i].c_str());
        else if (a == "--kv" && i + 1 < args.size()) kv = args[++i];
        else if (a == "--max-context" && i + 1 < args.size()) max_context = std::atoi(args[++i].c_str());
        else if (a == "--scout-k" && i + 1 < args.size()) scout_k = std::atoi(args[++i].c_str());
        else if (a == "--vram-cap" && i + 1 < args.size()) vram_cap = args[++i];
        else if (a == "--dry-run") dry_run = true;
    }

    if (model_path.empty()) {
        std::cerr << "Usage: radisalt serve --model <MODEL.basalt|MODEL.rad> "
                     "[--backend auto|cuda|hip] [--port 8080] [--kv nvfp4|int8|k8v4] "
                     "[--max-context 262144] [--scout-k 7] [--vram-cap <MiB>] [--dry-run]\n";
        return 1;
    }

    if (backend == "auto") {
        if (ends_with_ci(model_path, ".basalt")) backend = "cuda";
        else if (ends_with_ci(model_path, ".rad")) backend = "hip";
        else {
            std::cerr << "Cannot infer backend from extension; pass --backend cuda|hip\n";
            return 1;
        }
    }

    const fs::path root(repo_root);
    std::ostringstream cmd;
    if (backend == "cuda") {
        const fs::path exe = root / "engines" / "cuda" / "bin" / "basalt.exe";
        const std::string eff_kv = (kv == "auto") ? "nvfp4" : kv;
        cmd << quote_arg(exe.string()) << " serve --model " << quote_arg(model_path)
            << " --port " << port << " --kv " << eff_kv
            << " --max-context " << max_context;
    } else if (backend == "hip") {
        const fs::path exe = root / "engines" / "hip" / "build" / "bin" / "radiance.exe";
        const std::string eff_kv = (kv == "auto") ? "k8v4" : kv;
        cmd << quote_arg(exe.string()) << " --model " << quote_arg(model_path)
            << " --port " << port << " --kv-cache-dtype " << eff_kv
            << " --max-model-len " << max_context
            << " --scout-k " << scout_k;
        if (!vram_cap.empty()) cmd << " --vram-cap " << vram_cap;
    } else {
        std::cerr << "Unknown backend: " << backend << "\n";
        return 1;
    }

    std::cout << "[radisalt serve] backend=" << backend << "\n";
    std::cout << "  cmd: " << cmd.str() << "\n";
    if (dry_run) return 0;
    return std::system(cmd.str().c_str());
}

int cmd_bench(const std::string& repo_root, const std::vector<std::string>& args) {
    const fs::path root(repo_root);
    bool dry_run = false;
    std::string suite;
    for (const auto& a : args) {
        if (a == "--dry-run") dry_run = true;
        else if (a == "--list") suite.clear();
        else if (suite.empty()) suite = a;
    }

    if (suite.empty()) {
        std::cout << "Available RadiSalt-MMAScout benchmark suites:\n"
                  << "  cuda-oneshot     8-bot parallel one-shot race (benchmarks/oneshot_harness/run_oneshot_harness.py)\n"
                  << "  cuda-concurrency 4/8/16/32-bot concurrency sweep (benchmarks/run_concurrency_sweep.py)\n"
                  << "  cuda-hotswap     Gen 6 Multi-Swarm PCIe DMA hot-swap (benchmarks/run_multiswarm_hotswap_bench.py)\n"
                  << "  cuda-kv-nvfp4    NVFP4 long-context KV benchmark (benchmarks/run_qwen4_kv_nvfp4_bench.py)\n"
                  << "  hip-mmascout     Strix Halo hybrid eval (engines/hip/scripts/mmascout_eval.py)\n"
                  << "  hip-swarm-kv     Strix Halo v0.10.0 Swarm-KV eval (engines/hip/scripts/swarm_kv_eval.py)\n"
                  << "  hip-concurrency  Strix Halo concurrency eval (engines/hip/scripts/concurrency_eval.py)\n";
        return 0;
    }

    fs::path script;
    if (suite == "cuda-oneshot")          script = root / "benchmarks" / "oneshot_harness" / "run_oneshot_harness.py";
    else if (suite == "cuda-concurrency") script = root / "benchmarks" / "run_concurrency_sweep.py";
    else if (suite == "cuda-hotswap")     script = root / "benchmarks" / "run_multiswarm_hotswap_bench.py";
    else if (suite == "cuda-kv-nvfp4")    script = root / "benchmarks" / "run_qwen4_kv_nvfp4_bench.py";
    else if (suite == "hip-mmascout")     script = root / "engines" / "hip" / "scripts" / "mmascout_eval.py";
    else if (suite == "hip-swarm-kv")     script = root / "engines" / "hip" / "scripts" / "swarm_kv_eval.py";
    else if (suite == "hip-concurrency")  script = root / "engines" / "hip" / "scripts" / "concurrency_eval.py";
    else {
        std::cerr << "Unknown benchmark suite: " << suite << " (run `radisalt bench --list`)\n";
        return 1;
    }

    const std::string cmd = "python -u " + quote_arg(script.string());
    std::cout << "[radisalt bench] suite=" << suite << "\n";
    std::cout << "  cmd: " << cmd << "\n";
    if (dry_run) return 0;
    return std::system(cmd.c_str());
}

int cmd_ui(const std::string& repo_root, const std::vector<std::string>& args) {
    std::string host = "127.0.0.1";
    int port = 8787;
    bool dry_run = false;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--host" && i + 1 < args.size()) host = args[++i];
        else if (args[i] == "--port" && i + 1 < args.size()) port = std::atoi(args[++i].c_str());
        else if (args[i] == "--dry-run") dry_run = true;
    }

    const fs::path script = fs::path(repo_root) / "ui" / "server.py";
    std::ostringstream cmd;
    cmd << "python -u " << quote_arg(script.string())
        << " --host " << host << " --port " << port;

    std::cout << "[radisalt ui] http://" << host << ":" << port << "\n";
    std::cout << "  cmd: " << cmd.str() << "\n";
    if (dry_run) return 0;
    return std::system(cmd.str().c_str());
}

}  // namespace radisalt
