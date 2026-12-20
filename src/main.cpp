// Copyright (c) 2026 FlopSter Studios (MIT License)
#include "radisalt/commands.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace {

void print_help() {
    std::cout
        << "RadiSalt-MMAScout v" << radisalt::kVersion
        << " — Unified C++20 Control Plane (CUDA Basalt + HIP Radiance)\n\n"
        << "Usage: radisalt <command> [options]\n\n"
        << "Commands:\n"
        << "  doctor                  Probe NVIDIA/AMD GPUs, RAM, toolchains, and engine binaries\n"
        << "  inspect <file>          Zero-copy binary inspection of .basalt, .rad (RAD2), or .scout\n"
        << "  catalog [options]       List verified model packs (--backend cuda|hip|scout --verify-local)\n"
        << "  convert [options]       Unified converter dispatcher (convert.py / rad-convert / scout_map.py)\n"
        << "  serve   [options]       Auto-route .basalt (CUDA) or .rad (HIP) to the right engine\n"
        << "  bench   [suite|--list]  Run curated CUDA or HIP benchmark suites\n"
        << "  ui      [options]       Launch unified web Control Panel (--port 8787 --host 127.0.0.1)\n"
        << "  --version               Print version\n"
        << "  --help                  Print this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_help();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-V") {
        std::cout << "radisalt " << radisalt::kVersion << "\n";
        return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_help();
        return 0;
    }

    const std::string repo_root = radisalt::find_repo_root(argv[0]);
    std::vector<std::string> rest;
    for (int i = 2; i < argc; ++i) rest.emplace_back(argv[i]);

    if (cmd == "doctor")  return radisalt::cmd_doctor(repo_root);
    if (cmd == "inspect") return radisalt::cmd_inspect(rest);
    if (cmd == "catalog") return radisalt::cmd_catalog(repo_root, rest);
    if (cmd == "convert") return radisalt::cmd_convert(repo_root, rest);
    if (cmd == "serve")   return radisalt::cmd_serve(repo_root, rest);
    if (cmd == "bench")   return radisalt::cmd_bench(repo_root, rest);
    if (cmd == "ui")      return radisalt::cmd_ui(repo_root, rest);

    std::cerr << "Unknown command: " << cmd << "\n";
    print_help();
    return 1;
}
