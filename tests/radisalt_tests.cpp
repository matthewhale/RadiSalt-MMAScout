// Copyright (c) 2026 FlopSter Studios (MIT License)
#include "radisalt/catalog.hpp"
#include "radisalt/inspect.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

namespace {

#pragma pack(push, 1)
struct TestBasaltHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_sections;
    uint64_t file_bytes;
    uint8_t part;
    uint8_t extra_parts;
    uint8_t pad[6];
    uint8_t pack_id[32];
};

struct TestBasaltEntry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t pad[15];
};

struct TestRadHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t file_bytes;
    uint64_t arch_id;
    uint64_t model_name;
    uint64_t quant;
    uint64_t recipe;
    uint64_t created_by;
    uint64_t str_off;
    uint64_t str_bytes;
    uint64_t meta_off;
    uint64_t meta_count;
    uint64_t dir_off;
    uint64_t dir_count;
    uint64_t plane_off;
    uint64_t plane_count;
    uint64_t enc_off;
    uint64_t enc_count;
    uint64_t vocab_off;
    uint64_t vocab_bytes;
    uint64_t prof_off;
    uint64_t prof_count;
    uint64_t data_off;
    uint64_t data_bytes;
    uint64_t aux_vocab_off;
    uint64_t aux_vocab_bytes;
    uint64_t reserved[6];
};
#pragma pack(pop)

void test_basalt_inspect() {
    const fs::path tmp = fs::temp_directory_path() / "radisalt_test_synthetic.basalt";
    {
        TestBasaltHeader hdr{};
        std::memcpy(hdr.magic, "BASALTMF", 8);
        hdr.version = 3;
        hdr.n_sections = 2;
        hdr.file_bytes = 64 + 256;
        hdr.part = 0;
        hdr.extra_parts = 1;

        TestBasaltEntry e0{};
        std::strncpy(e0.name, "meta", sizeof(e0.name) - 1);
        e0.offset = 65536;
        e0.bytes = 4096;
        e0.part = 0;

        TestBasaltEntry e1{};
        std::strncpy(e1.name, "experts", sizeof(e1.name) - 1);
        e1.offset = 131072;
        e1.bytes = 1073741824ull;
        e1.part = 1;

        std::ofstream out(tmp, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(&e0), sizeof(e0));
        out.write(reinterpret_cast<const char*>(&e1), sizeof(e1));
    }

    auto res = radisalt::inspect_model_file(tmp.string());
    fs::remove(tmp);

    assert(res.ok());
    assert(res.kind == radisalt::ContainerKind::Basalt);
    assert(res.format_version == 3);
    assert(res.basalt_part == 0);
    assert(res.basalt_extra_parts == 1);
    assert(res.basalt_sections.size() == 2);
    assert(res.basalt_sections[0].name == "meta");
    assert(res.basalt_sections[1].name == "experts");
    assert(res.basalt_sections[1].part == 1);
    std::cout << "[PASS] test_basalt_inspect\n";
}

void test_rad2_inspect() {
    const fs::path tmp = fs::temp_directory_path() / "radisalt_test_synthetic.rad";
    std::vector<char> str_blob;
    str_blob.push_back('\0');
    auto add_str = [&](const char* s) -> uint64_t {
        uint64_t off = str_blob.size();
        while (*s) str_blob.push_back(*s++);
        str_blob.push_back('\0');
        return off;
    };

    TestRadHeader hdr{};
    hdr.magic = 0x31444152u;  // "RAD1"
    hdr.version = 2u;
    hdr.arch_id = add_str("qwen4exp");
    hdr.model_name = add_str("qwen4-35b-a3b-mmascout-df2");
    hdr.quant = add_str("w4nl+i8");
    hdr.created_by = add_str("rad-convert test");
    hdr.str_off = sizeof(TestRadHeader);
    hdr.str_bytes = str_blob.size();
    hdr.dir_count = 20480;
    hdr.plane_count = 40960;
    hdr.enc_count = 6;
    hdr.data_bytes = 42500000000ull;
    hdr.file_bytes = sizeof(TestRadHeader) + str_blob.size();

    {
        std::ofstream out(tmp, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(str_blob.data(), static_cast<std::streamsize>(str_blob.size()));
    }

    auto res = radisalt::inspect_model_file(tmp.string());
    fs::remove(tmp);

    assert(res.ok());
    assert(res.kind == radisalt::ContainerKind::Rad2);
    assert(res.format_version == 2);
    assert(res.rad_arch_id == "qwen4exp");
    assert(res.rad_model_name == "qwen4-35b-a3b-mmascout-df2");
    assert(res.rad_quant == "w4nl+i8");
    assert(res.rad_created_by == "rad-convert test");
    assert(res.rad_dir_count == 20480);
    std::cout << "[PASS] test_rad2_inspect\n";
}

void test_catalog_load(const std::string& repo_root) {
    radisalt::Catalog cat;
    std::string err;
    const std::string path = (fs::path(repo_root) / "models" / "catalog.json").string();
    bool ok = radisalt::load_catalog(path, cat, err);
    if (!ok) {
        std::cerr << "Catalog load failed: " << err << "\n";
    }
    assert(ok);
    assert(cat.project == "RadiSalt-MMAScout");
    assert(cat.packs.size() >= 5);
    assert(radisalt::find_pack(cat, "qwen4-35b-a3b-nvfp4-cuda") != nullptr);
    assert(radisalt::find_pack(cat, "qwen4-35b-a3b-mmascout-df2-hip") != nullptr);
    std::cout << "[PASS] test_catalog_load (" << cat.packs.size() << " packs)\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string repo_root = (argc > 1) ? argv[1] : ".";
    test_basalt_inspect();
    test_rad2_inspect();
    test_catalog_load(repo_root);
    std::cout << "All radisalt unit tests passed.\n";
    return 0;
}
