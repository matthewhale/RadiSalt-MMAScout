// Copyright (c) 2026 FlopSter Studios (MIT License)
#include "radisalt/inspect.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace radisalt {

namespace {

#pragma pack(push, 1)
struct BasaltRawHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_sections;
    uint64_t file_bytes;
    uint8_t part;
    uint8_t extra_parts;
    uint8_t pad[6];
    uint8_t pack_id[32];
};

struct BasaltRawEntry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t pad[15];
};

struct RadRawHeader {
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

static_assert(sizeof(BasaltRawHeader) == 64, "BasaltRawHeader must be 64 bytes");
static_assert(sizeof(BasaltRawEntry) == 128, "BasaltRawEntry must be 128 bytes");
static_assert(sizeof(RadRawHeader) == 248, "RadRawHeader must be 248 bytes");

constexpr uint32_t kRadMagic = 0x31444152u;  // "RAD1" little-endian

std::string read_rad_string(const std::vector<char>& blob, uint64_t off) {
    if (off == 0 || off >= blob.size()) return {};
    const char* start = blob.data() + off;
    size_t max_len = blob.size() - static_cast<size_t>(off);
    size_t len = 0;
    while (len < max_len && start[len] != '\0') ++len;
    return std::string(start, len);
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

}  // namespace

const char* container_kind_name(ContainerKind kind) {
    switch (kind) {
        case ContainerKind::Basalt: return "BASALT (.basalt)";
        case ContainerKind::Rad2:   return "RAD2 (.rad)";
        case ContainerKind::Scout:  return "SCOUT (.scout)";
        default:                    return "UNKNOWN";
    }
}

InspectResult inspect_model_file(const std::string& path) {
    InspectResult res;
    res.path = path;

    std::error_code ec;
    if (!fs::exists(path, ec)) {
        res.error = "File does not exist: " + path;
        return res;
    }
    res.disk_bytes = fs::file_size(path, ec);
    if (ec) {
        res.error = "Failed to stat file: " + ec.message();
        return res;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        res.error = "Failed to open file for reading: " + path;
        return res;
    }

    char probe[16] = {};
    in.read(probe, sizeof(probe));
    const std::streamsize got = in.gcount();
    if (got < 8) {
        res.error = "File too small (< 8 bytes)";
        return res;
    }

    // 1. Check .basalt ("BASALTMF")
    if (std::memcmp(probe, "BASALTMF", 8) == 0) {
        if (res.disk_bytes < sizeof(BasaltRawHeader)) {
            res.error = "Truncated .basalt header";
            return res;
        }
        in.seekg(0, std::ios::beg);
        BasaltRawHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in) {
            res.error = "Failed to read .basalt header";
            return res;
        }
        res.kind = ContainerKind::Basalt;
        res.format_version = hdr.version;
        res.header_file_bytes = hdr.file_bytes;
        res.basalt_part = hdr.part;
        res.basalt_extra_parts = hdr.extra_parts;

        const uint32_t max_sections = std::min<uint32_t>(hdr.n_sections, 511u);
        res.basalt_sections.reserve(max_sections);
        for (uint32_t i = 0; i < max_sections; ++i) {
            BasaltRawEntry ent{};
            in.read(reinterpret_cast<char*>(&ent), sizeof(ent));
            if (!in) break;
            size_t nlen = 0;
            while (nlen < sizeof(ent.name) && ent.name[nlen] != '\0') ++nlen;
            BasaltSection sec;
            sec.name.assign(ent.name, nlen);
            sec.offset = ent.offset;
            sec.bytes = ent.bytes;
            sec.part = ent.part;
            res.basalt_sections.push_back(std::move(sec));
        }
        return res;
    }

    // 2. Check .rad (RAD1 little-endian magic 0x31444152)
    uint32_t magic32 = 0;
    std::memcpy(&magic32, probe, sizeof(magic32));
    if (magic32 == kRadMagic) {
        if (res.disk_bytes < sizeof(RadRawHeader)) {
            res.error = "Truncated .rad header";
            return res;
        }
        in.seekg(0, std::ios::beg);
        RadRawHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in) {
            res.error = "Failed to read .rad header";
            return res;
        }
        res.kind = ContainerKind::Rad2;
        res.format_version = hdr.version;
        res.header_file_bytes = hdr.file_bytes;
        res.rad_dir_count = hdr.dir_count;
        res.rad_plane_count = hdr.plane_count;
        res.rad_enc_count = hdr.enc_count;
        res.rad_data_bytes = hdr.data_bytes;

        // Read string blob if within reasonable bounds (up to 64 MiB)
        if (hdr.str_bytes > 0 && hdr.str_bytes <= (64ull << 20) &&
            hdr.str_off + hdr.str_bytes <= res.disk_bytes) {
            std::vector<char> blob(static_cast<size_t>(hdr.str_bytes));
            in.seekg(static_cast<std::streamoff>(hdr.str_off), std::ios::beg);
            if (in.read(blob.data(), static_cast<std::streamsize>(blob.size()))) {
                res.rad_arch_id = read_rad_string(blob, hdr.arch_id);
                res.rad_model_name = read_rad_string(blob, hdr.model_name);
                res.rad_quant = read_rad_string(blob, hdr.quant);
                res.rad_recipe = read_rad_string(blob, hdr.recipe);
                res.rad_created_by = read_rad_string(blob, hdr.created_by);
            }
        }
        return res;
    }

    // 3. Check .scout (PyTorch zip archive PK\x03\x04 + .scout extension)
    if (ends_with_ci(path, ".scout") && probe[0] == 'P' && probe[1] == 'K') {
        res.kind = ContainerKind::Scout;
        res.format_version = 1;
        res.header_file_bytes = res.disk_bytes;
        return res;
    }

    res.error = "Unrecognized container magic (expected BASALTMF, RAD1, or .scout)";
    return res;
}

}  // namespace radisalt
