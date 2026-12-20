// Copyright (c) 2026 FlopSter Studios (MIT License)
#pragma once

#include <string>
#include <vector>

namespace radisalt {

struct CatalogPack {
    std::string id;
    std::string name;
    std::string backend;  // "cuda", "hip", "scout"
    std::string format;   // "basalt", "rad2", "scout"
    double size_gib = 0.0;
    std::string precision;
    std::string hardware;
    std::string default_local_path;
    std::string convert_command;
    std::string verified_scores;
};

struct Catalog {
    std::string project;
    std::string version;
    std::vector<CatalogPack> packs;
};

bool load_catalog(const std::string& json_path, Catalog& out, std::string& err);
const CatalogPack* find_pack(const Catalog& cat, const std::string& id);

}  // namespace radisalt
