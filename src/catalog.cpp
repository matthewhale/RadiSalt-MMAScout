// Copyright (c) 2026 FlopSter Studios (MIT License)
#include "radisalt/catalog.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace radisalt {

namespace {

// Minimal, strict recursive-descent JSON reader for models/catalog.json
struct JsonParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < src.size() && src[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        const char* start = src.c_str() + pos;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) return false;
        pos = static_cast<size_t>(end - src.c_str());
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && src.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (c == 'f' && src.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (c == 'n' && src.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        double num = 0.0;
        return parse_number(num);
    }

    bool parse_pack(CatalogPack& p) {
        if (!consume('{')) return false;
        if (consume('}')) return true;
        while (true) {
            std::string key;
            if (!parse_string(key) || !consume(':')) return false;
            if (key == "id") { if (!parse_string(p.id)) return false; }
            else if (key == "name") { if (!parse_string(p.name)) return false; }
            else if (key == "backend") { if (!parse_string(p.backend)) return false; }
            else if (key == "format") { if (!parse_string(p.format)) return false; }
            else if (key == "size_gib") { if (!parse_number(p.size_gib)) return false; }
            else if (key == "precision") { if (!parse_string(p.precision)) return false; }
            else if (key == "hardware") { if (!parse_string(p.hardware)) return false; }
            else if (key == "default_local_path") { if (!parse_string(p.default_local_path)) return false; }
            else if (key == "convert_command") { if (!parse_string(p.convert_command)) return false; }
            else if (key == "verified_scores") { if (!parse_string(p.verified_scores)) return false; }
            else { if (!skip_value()) return false; }

            if (consume('}')) return true;
            if (!consume(',')) return false;
        }
    }
};

}  // namespace

bool load_catalog(const std::string& json_path, Catalog& out, std::string& err) {
    std::ifstream in(json_path);
    if (!in) {
        err = "Could not open catalog file: " + json_path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();

    JsonParser parser{content, 0};
    if (!parser.consume('{')) {
        err = "Catalog JSON must start with '{'";
        return false;
    }
    if (parser.consume('}')) return true;

    while (true) {
        std::string key;
        if (!parser.parse_string(key) || !parser.consume(':')) {
            err = "Malformed key in catalog JSON";
            return false;
        }
        if (key == "project") {
            if (!parser.parse_string(out.project)) { err = "Invalid project"; return false; }
        } else if (key == "version") {
            if (!parser.parse_string(out.version)) { err = "Invalid version"; return false; }
        } else if (key == "packs") {
            if (!parser.consume('[')) { err = "Expected '[' for packs"; return false; }
            if (!parser.consume(']')) {
                while (true) {
                    CatalogPack p;
                    if (!parser.parse_pack(p)) { err = "Malformed pack entry"; return false; }
                    out.packs.push_back(std::move(p));
                    if (parser.consume(']')) break;
                    if (!parser.consume(',')) { err = "Expected ',' in packs array"; return false; }
                }
            }
        } else {
            if (!parser.skip_value()) { err = "Malformed value for key: " + key; return false; }
        }

        if (parser.consume('}')) break;
        if (!parser.consume(',')) {
            err = "Expected ',' between top-level catalog fields";
            return false;
        }
    }
    return true;
}

const CatalogPack* find_pack(const Catalog& cat, const std::string& id) {
    for (const auto& p : cat.packs) {
        if (p.id == id) return &p;
    }
    return nullptr;
}

}  // namespace radisalt
