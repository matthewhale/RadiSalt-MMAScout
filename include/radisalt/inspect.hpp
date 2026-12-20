// Copyright (c) 2026 FlopSter Studios (MIT License)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace radisalt {

enum class ContainerKind {
    Unknown,
    Basalt,
    Rad2,
    Scout,
};

struct BasaltSection {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t part = 0;
};

struct InspectResult {
    ContainerKind kind = ContainerKind::Unknown;
    std::string path;
    uint64_t disk_bytes = 0;
    uint64_t header_file_bytes = 0;
    uint32_t format_version = 0;
    std::string error;

    // Basalt (.basalt) metadata
    uint8_t basalt_part = 0;
    uint8_t basalt_extra_parts = 0;
    std::vector<BasaltSection> basalt_sections;

    // Radiance (.rad RAD2) metadata
    std::string rad_arch_id;
    std::string rad_model_name;
    std::string rad_quant;
    std::string rad_recipe;
    std::string rad_created_by;
    uint64_t rad_dir_count = 0;
    uint64_t rad_plane_count = 0;
    uint64_t rad_enc_count = 0;
    uint64_t rad_data_bytes = 0;

    bool ok() const { return error.empty() && kind != ContainerKind::Unknown; }
};

InspectResult inspect_model_file(const std::string& path);
const char* container_kind_name(ContainerKind kind);

}  // namespace radisalt
