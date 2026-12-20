// Copyright (c) 2026 FlopSter Studios (MIT License)
#pragma once

#include <string>
#include <vector>

namespace radisalt {

constexpr const char* kVersion = "0.1.0";

std::string find_repo_root(const std::string& argv0);

int cmd_doctor(const std::string& repo_root);
int cmd_inspect(const std::vector<std::string>& args);
int cmd_catalog(const std::string& repo_root, const std::vector<std::string>& args);
int cmd_convert(const std::string& repo_root, const std::vector<std::string>& args);
int cmd_serve(const std::string& repo_root, const std::vector<std::string>& args);
int cmd_bench(const std::string& repo_root, const std::vector<std::string>& args);
int cmd_ui(const std::string& repo_root, const std::vector<std::string>& args);

}  // namespace radisalt
