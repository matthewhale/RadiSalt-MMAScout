// Copyright (c) 2026 FlopSter Studios (borrowllm.com). All rights reserved.
// MMAScout-Pascal (sm_61 / GTX 1080 Ti) — Standalone Qwen4-35B-A3B CLI & OpenAI HTTP Server.
#include "basalt/scout/pascal/pascal_qwen4_engine.hpp"
#include "basalt/scout/pascal/pascal_qwen4_kernels.cuh"
#include "basalt/artifact/dequant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef pascal
#undef pascal
#endif
#pragma comment(lib, "ws2_32.lib")
#endif

using namespace basalt::scout::pascal;

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// ============================================================================
// Self-Test: Verify all sm_61 quantized GEMV kernels vs CPU reference (dequant.hpp)
// ============================================================================
int run_kernel_self_test() {
    printf("==========================================================================\n");
    printf("  MMAScout-Pascal (sm_61) Qwen4 Kernel Parity Self-Test\n");
    printf("==========================================================================\n");

    const int M = 64, K = 2048;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);

    std::vector<float> h_x(K), h_y(M), h_ref(M), tmp_row(K);
    for (float& v : h_x) v = fdist(rng);

    float *d_x = nullptr, *d_y = nullptr;
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    auto test_type = [&](const char* name, uint32_t tid, size_t blk_elems, size_t blk_bytes,
                         auto dequant_blk_fn) -> bool {
        const size_t n_blk = static_cast<size_t>(K) / blk_elems;
        const size_t row_b = n_blk * blk_bytes;
        std::vector<uint8_t> h_w(static_cast<size_t>(M) * row_b);
        for (auto& b : h_w) b = static_cast<uint8_t>(bdist(rng));

        // Ensure FP16 / scale fields are finite positive values (no NaN/Inf)
        for (int r = 0; r < M; ++r) {
            for (size_t bi = 0; bi < n_blk; ++bi) {
                uint8_t* blk = h_w.data() + static_cast<size_t>(r) * row_b + bi * blk_bytes;
                if (tid == GGML_Q8_0 || tid == GGML_IQ4_XS) {
                    blk[0] = 0x00; blk[1] = 0x38; // fp16 0.5
                } else if (tid == GGML_Q4_K || tid == GGML_Q5_K) {
                    blk[0] = 0x00; blk[1] = 0x38; // d = 0.5
                    blk[2] = 0x00; blk[3] = 0x34; // dmin = 0.25
                } else if (tid == GGML_Q6_K) {
                    blk[208] = 0x00; blk[209] = 0x38; // d = 0.5 at end
                } else if (tid == GGML_NVFP4) {
                    for (int s = 0; s < 4; ++s) blk[s] = 0x38; // E4M3 1.0
                } else if (tid == GGML_BF16) {
                    for (size_t k = 0; k < blk_elems; ++k) {
                        float fv = fdist(rng);
                        uint32_t fb; std::memcpy(&fb, &fv, 4);
                        uint16_t bf = static_cast<uint16_t>(fb >> 16);
                        blk[2 * k] = static_cast<uint8_t>(bf & 0xFF);
                        blk[2 * k + 1] = static_cast<uint8_t>(bf >> 8);
                    }
                }
            }
            for (size_t bi = 0; bi < n_blk; ++bi) {
                dequant_blk_fn(h_w.data() + static_cast<size_t>(r) * row_b + bi * blk_bytes,
                               tmp_row.data() + bi * blk_elems);
            }
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += static_cast<double>(tmp_row[c]) * h_x[c];
            h_ref[r] = static_cast<float>(acc);
        }

        void* d_w = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        launch_gemv_sm61(tid, d_w, d_x, d_y, M, K, nullptr, 1.0f);
        cudaDeviceSynchronize();
        cudaMemcpy(h_y.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_w);

        double cos = cosine_sim(h_y, h_ref);
        bool pass = cos > 0.99999;
        printf("  [%-6s] type=%2u (%dx%d): cos=%.7f (%s)\n", name, tid, M, K, cos, pass ? "PASS" : "FAIL");
        return pass;
    };

    bool ok = true;
    ok &= test_type("Q8_0",   GGML_Q8_0,   32,  34,  basalt::dequantize_q8_0);
    ok &= test_type("Q4_K",   GGML_Q4_K,   256, 144, basalt::dequantize_q4_K);
    ok &= test_type("Q5_K",   GGML_Q5_K,   256, 176, basalt::dequantize_q5_K);
    ok &= test_type("Q6_K",   GGML_Q6_K,   256, 210, basalt::dequantize_q6_K);
    ok &= test_type("IQ4_XS", GGML_IQ4_XS, 256, 136, basalt::dequantize_iq4_xs);
    ok &= test_type("NVFP4",  GGML_NVFP4,  64,  36,  basalt::dequantize_nvfp4);
    ok &= test_type("BF16",   GGML_BF16,   32,  64,  [](const uint8_t* p, float* o) { basalt::dequantize_bf16(p, o, 32); });

    cudaFree(d_x);
    cudaFree(d_y);
    printf("\nSELF-TEST RESULT: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}

// ============================================================================
// Minimal JSON helpers for OpenAI-compatible HTTP Server
// ============================================================================
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string extract_json_string_field(const std::string& body, const std::string& key, size_t from = 0, size_t* end_pos = nullptr) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat, from);
    if (pos == std::string::npos) return {};
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return {};
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n' || body[pos] == '\r')) ++pos;
    if (pos >= body.size() || body[pos] != '"') return {};
    ++pos;
    std::string out;
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '"') {
            if (end_pos) *end_pos = pos;
            return out;
        }
        if (c == '\\' && pos < body.size()) {
            char e = body[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(e);    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

double extract_json_num_field(const std::string& body, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return def;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return def;
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) ++pos;
    if (pos >= body.size()) return def;
    return std::strtod(body.c_str() + pos, nullptr);
}

#ifdef _WIN32
void send_http(SOCKET sock, int code, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    send(sock, resp.data(), static_cast<int>(resp.size()), 0);
}

int run_http_server(PascalQwen4Engine& engine, const std::string& host, int port, const std::string& model_name) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup failed\n");
        return 1;
    }

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        fprintf(stderr, "socket() failed\n");
        WSACleanup();
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR ||
        listen(srv, 16) == SOCKET_ERROR) {
        fprintf(stderr, "bind/listen failed on %s:%d\n", host.c_str(), port);
        closesocket(srv);
        WSACleanup();
        return 1;
    }

    printf("\n[Pascal-sm61] OpenAI-compatible HTTP server listening on http://%s:%d\n", host.c_str(), port);
    printf("  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions\n");
    fflush(stdout);

    std::mutex eng_mu;
    for (;;) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;

        std::string req;
        char buf[4096];
        size_t content_len = 0;
        size_t header_end = std::string::npos;
        for (;;) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < header_end) {
                        content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl + 15, nullptr, 10));
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }

        if (header_end == std::string::npos) {
            closesocket(cli);
            continue;
        }

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::string body = req.substr(header_end + 4, content_len);

        if (first_line.rfind("OPTIONS ", 0) == 0) {
            send_http(cli, 204, "No Content", "text/plain", "");
        } else if (first_line.rfind("GET /health", 0) == 0) {
            auto kvs = engine.kv_cache().stats();
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"backend\":\"pascal-sm61\",\"model\":\"" << json_escape(model_name)
                << "\",\"expert_vram_slots\":" << engine.expert_vram_slots()
                << ",\"expert_hits\":" << engine.expert_hits()
                << ",\"expert_misses\":" << engine.expert_misses()
                << ",\"kv_vram_pages_used\":" << kvs.vram_pages_used << "}";
            send_http(cli, 200, "OK", "application/json", oss.str());
        } else if (first_line.rfind("GET /v1/models", 0) == 0) {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) +
                               "\",\"object\":\"model\",\"owned_by\":\"mmascout-pascal-sm61\"}]}";
            send_http(cli, 200, "OK", "application/json", json);
        } else if (first_line.rfind("POST /v1/chat/completions", 0) == 0 ||
                   first_line.rfind("POST /v1/completions", 0) == 0) {
            const bool is_chat = (first_line.rfind("POST /v1/chat/completions", 0) == 0);
            SamplingParams sp;
            sp.max_tokens  = static_cast<int>(extract_json_num_field(body, "max_tokens", 128));
            sp.temperature = static_cast<float>(extract_json_num_field(body, "temperature", 0.0));
            sp.top_p       = static_cast<float>(extract_json_num_field(body, "top_p", 0.95));
            sp.top_k       = static_cast<int>(extract_json_num_field(body, "top_k", 20));

            std::string prompt_text;
            if (is_chat) {
                // Parse messages array (role + content pairs)
                std::string formatted;
                size_t scan = 0;
                while (true) {
                    size_t r_end = 0, c_end = 0;
                    std::string role = extract_json_string_field(body, "role", scan, &r_end);
                    if (role.empty()) break;
                    std::string content = extract_json_string_field(body, "content", r_end, &c_end);
                    formatted += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
                    scan = (c_end > r_end) ? c_end : r_end;
                }
                formatted += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
                prompt_text = formatted;
            } else {
                prompt_text = extract_json_string_field(body, "prompt");
            }

            std::lock_guard<std::mutex> lk(eng_mu);
            auto prompt_ids = engine.tokenizer().encode(prompt_text);
            std::vector<int32_t> out_ids;
            PascalRunStats st{};
            std::string err;
            bool ok = engine.generate(prompt_ids, sp, out_ids, st, err);
            if (!ok) {
                send_http(cli, 500, "Internal Server Error", "application/json",
                          "{\"error\":\"" + json_escape(err) + "\"}");
            } else {
                // Strip trailing stop token from decoded text
                if (!out_ids.empty() && engine.tokenizer().is_stop_token(out_ids.back())) {
                    out_ids.pop_back();
                }
                std::string text = engine.tokenizer().decode(out_ids);
                double tok_s = st.decode_ms > 0.0 ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
                printf("[HTTP] prompt=%d tok (%.1f ms) | gen=%d tok (%.1f ms, %.2f tok/s) | exp_hit=%.1f%% | mtp=%llu/%llu (%.1f%%)\n",
                       st.prompt_tokens, st.prefill_ms, st.generated_tokens, st.decode_ms, tok_s,
                       (st.expert_vram_hits + st.expert_vram_miss) > 0
                           ? (100.0 * st.expert_vram_hits / (st.expert_vram_hits + st.expert_vram_miss))
                           : 0.0,
                       (unsigned long long)st.mtp_accepted,
                       (unsigned long long)st.mtp_drafted,
                       st.mtp_drafted > 0 ? (100.0 * st.mtp_accepted / st.mtp_drafted) : 0.0);
                fflush(stdout);

                const char* fin_reason = (!out_ids.empty() && engine.tokenizer().is_stop_token(out_ids.back()))
                                         ? "stop"
                                         : (st.generated_tokens >= sp.max_tokens ? "length" : "stop");
                std::ostringstream oss;
                if (is_chat) {
                    oss << "{\"id\":\"chatcmpl-pascal\",\"object\":\"chat.completion\",\"model\":\""
                        << json_escape(model_name) << "\",\"choices\":[{\"index\":0,\"message\":{"
                        << "\"role\":\"assistant\",\"content\":\"" << json_escape(text)
                        << "\"},\"finish_reason\":\"" << fin_reason << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                        << ",\"completion_tokens\":" << st.generated_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
                } else {
                    oss << "{\"id\":\"cmpl-pascal\",\"object\":\"text_completion\",\"model\":\""
                        << json_escape(model_name) << "\",\"choices\":[{\"index\":0,\"text\":\""
                        << json_escape(text) << "\",\"finish_reason\":\"" << fin_reason << "\"}],\"usage\":{\"prompt_tokens\":"
                        << st.prompt_tokens << ",\"completion_tokens\":" << st.generated_tokens
                        << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
                }
                send_http(cli, 200, "OK", "application/json", oss.str());
            }
        } else {
            send_http(cli, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
        }
        closesocket(cli);
    }

    closesocket(srv);
    WSACleanup();
    return 0;
}
#endif

void print_usage() {
    printf("Usage: mmascout_pascal_serve.exe [options]\n"
           "  --self-test                  Run sm_61 quantized GEMV kernel parity self-test\n"
           "  --model <path.basalt>        Path to Qwen4 .basalt model file\n"
           "  --prompt <text>              Single prompt to run in CLI mode\n"
           "  --system <text>              Optional system prompt\n"
           "  --raw                        Do not wrap prompt in ChatML template\n"
           "  --think                      Enable <think> mode in ChatML\n"
           "  --max-tokens <N>             Max tokens to generate (default: 64)\n"
           "  --temp <F>                   Sampling temperature (default: 0.0 greedy)\n"
           "  --kv-pages <N>               VRAM KV pages of 64 tokens (default: 256 = 16k; 2048 = 128k, 4096 = 256k)\n"
           "  --kv-q4                      Use Q4_0 Paged KV cache (default; 3.55x smaller)\n"
           "  --kv-fp16                    Use FP16 Paged KV cache\n"
           "  --vram-reserve <MiB>         VRAM reserve in MiB (default: 1024)\n"
           "  --no-mtp                     Disable native 1-layer MTP speculative decoding\n"
           "  --mtp-k <1..3>               MTP speculative draft depth K (default: 1)\n"
           "  --serve                      Start OpenAI-compatible HTTP server\n"
           "  --host <ip>                  HTTP host (default: 127.0.0.1)\n"
           "  --port <N>                   HTTP port (default: 8080)\n");
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    bool serve = false;
    bool raw_prompt = false;
    bool think = false;
    std::string model_path;
    std::string prompt = "What is 2 + 2? Answer in one short sentence.";
    std::string system_prompt = "You are a helpful, concise assistant.";
    std::string host = "127.0.0.1";
    int port = 8080;

    PascalEngineConfig cfg;
    SamplingParams sp;
    sp.max_tokens = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--serve") serve = true;
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--think") think = true;
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) sp.max_tokens = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) sp.temperature = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--kv-pages" && i + 1 < argc) cfg.kv_vram_pages = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--kv-q4") cfg.kv_q4 = true;
        else if (a == "--kv-fp16") cfg.kv_q4 = false;
        else if (a == "--vram-reserve" && i + 1 < argc) cfg.vram_reserve_mib = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-mtp") cfg.enable_mtp = false;
        else if (a == "--mtp-k" && i + 1 < argc) cfg.mtp_draft_k = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
    }

    if (self_test) {
        return run_kernel_self_test();
    }

    if (model_path.empty()) {
        print_usage();
        return 1;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("==========================================================================\n");
    printf("  MMAScout-Pascal (sm_61) Qwen4-35B-A3B Runner — FlopSter Studios\n");
    printf("  GPU: %s (sm_%d%d) | VRAM: %.2f GiB | SMs: %d\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / 1073741824.0, prop.multiProcessorCount);
    printf("==========================================================================\n");

    PascalQwen4Engine engine;
    std::string err;
    if (!engine.load(model_path, cfg, err)) {
        fprintf(stderr, "[ERROR] Failed to load model: %s\n", err.c_str());
        return 1;
    }

    if (serve) {
#ifdef _WIN32
        return run_http_server(engine, host, port, "Qwen4-35B-A3B-Pascal-sm61");
#else
        fprintf(stderr, "HTTP server currently implemented for Windows Winsock2\n");
        return 1;
#endif
    }

    std::string full_prompt = raw_prompt
        ? prompt
        : engine.tokenizer().format_chat(system_prompt, prompt, think);
    auto prompt_ids = engine.tokenizer().encode(full_prompt);

    printf("\n[Prompt] (%zu tokens): %s\n", prompt_ids.size(), prompt.c_str());
    printf("[Output] ");
    fflush(stdout);

    std::vector<int32_t> out_ids;
    PascalRunStats st{};
    bool ok = engine.generate(
        prompt_ids, sp, out_ids, st, err,
        [&](int32_t tok, const std::string& piece) {
            if (!engine.tokenizer().is_stop_token(tok)) {
                printf("%s", piece.c_str());
                fflush(stdout);
            }
            return true;
        });

    printf("\n");
    if (!ok) {
        fprintf(stderr, "[ERROR] Generation failed: %s\n", err.c_str());
        return 1;
    }

    double prefill_tps = st.prefill_ms > 0.0 ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    double decode_tps  = st.decode_ms > 0.0 ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
    double hit_pct = (st.expert_vram_hits + st.expert_vram_miss) > 0
        ? (100.0 * st.expert_vram_hits / (st.expert_vram_hits + st.expert_vram_miss))
        : 0.0;

    printf("\n[Stats] Prefill: %d tok in %.1f ms (%.2f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
           st.prompt_tokens, st.prefill_ms, prefill_tps,
           st.generated_tokens, st.decode_ms, decode_tps);
    printf("[Cache] Expert VRAM hits: %llu / %llu (%.1f%%) | SharedKV pages matched=%u new=%u\n",
           (unsigned long long)st.expert_vram_hits,
           (unsigned long long)(st.expert_vram_hits + st.expert_vram_miss),
           hit_pct, st.kv_matched_pages, st.kv_new_pages);
    if (st.mtp_drafted > 0) {
        printf("[MTP]   Accepted: %llu / %llu (%.1f%%) | Avg tokens/step: %.2f\n",
               (unsigned long long)st.mtp_accepted,
               (unsigned long long)st.mtp_drafted,
               100.0 * st.mtp_accepted / st.mtp_drafted,
               1.0 + static_cast<double>(st.mtp_accepted) / st.mtp_drafted);
    }
    return 0;
}
