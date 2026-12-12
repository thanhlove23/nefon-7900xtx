#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"

#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace hf;

static OpenAiHttpServer* g_server = nullptr;
static void on_signal(int) {
    if (g_server) g_server->stop();
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string prefill_profile;
    EngineRuntimeConfig ecfg;
    ServerConfig scfg;
    int photon_dsa = -1;
    int photon_dsa_min_tail = -1;
    int photon_dsa_budget = -1;
    int photon_dsa_turn_budget = -1;
    int photon_dsa_max_coh = -1;
    float photon_comp_bias = -1.0f;
    bool photon_dsa_debug = false;

    auto set_env_int = [](const char* name, int value) {
        const std::string text = std::to_string(value);
        if (setenv(name, text.c_str(), 1) != 0) throw std::runtime_error(std::string("Unable to set ") + name);
    };
    auto set_env_float = [](const char* name, float value) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.8g", static_cast<double>(value));
        if (setenv(name, text, 1) != 0) throw std::runtime_error(std::string("Unable to set ") + name);
    };

    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            auto next_int = [&]() -> int {
                const std::string value = next();
                size_t parsed = 0;
                const int result = std::stoi(value, &parsed);
                if (parsed != value.size()) throw std::invalid_argument("Invalid integer for " + a);
                return result;
            };
            if (a == "--model" || a == "-m") model_dir = next();
            else if (a == "--host") scfg.host = next();
            else if (a == "--port") scfg.port = std::stoi(next());
            else if (a == "--model-id") scfg.model_id = next();
            else if (a == "--device") ecfg.device_id = std::stoi(next());
            else if (a == "--no-prefix-ring") ecfg.alloc_prefix_ring = false;
            else if (a == "--tier2-kv") ecfg.alloc_tier2_cold_kv = true;
            else if (a == "--mtp") ecfg.load_mtp = true;
            else if (a == "--lm-head-lora") ecfg.lm_head_lora_path = next();
            else if (a == "--dfly2") { ecfg.load_dfly2 = true; ecfg.dfly2_path = next(); }
            else if (a == "--draft-k") ecfg.dfly2_draft_k = std::stoi(next());
            else if (a == "--photon") { ecfg.load_photon = true; ecfg.photon_path = next(); }
            else if (a == "--photon-mode-b") ecfg.photon_mode_b = true;
            else if (a == "--photon-rolling-kv") ecfg.photon_rolling_kv = true;
            else if (a == "--rolling-kv-tail") {
                ecfg.rolling_kv_tail_tokens = next_int();
                if (ecfg.rolling_kv_tail_tokens <= 0) throw std::invalid_argument("--rolling-kv-tail must be > 0");
            }
            else if (a == "--photon-threshold") ecfg.photon_threshold = std::max(2048, std::stoi(next()));
            else if (a == "--prefill-profile") {
                prefill_profile = next();
                if (prefill_profile != "default" && prefill_profile != "lossless" &&
                    prefill_profile != "photon-dsa" && prefill_profile != "photon-dsa-fast") {
                    throw std::invalid_argument("--prefill-profile must be default, lossless, photon-dsa, or photon-dsa-fast");
                }
            }
            else if (a == "--photon-dsa") photon_dsa = 1;
            else if (a == "--no-photon-dsa") photon_dsa = 0;
            else if (a == "--photon-dsa-min-tail") {
                photon_dsa_min_tail = next_int();
                if (photon_dsa_min_tail < 0) throw std::invalid_argument("--photon-dsa-min-tail must be >= 0");
            }
            else if (a == "--photon-dsa-budget") {
                photon_dsa_budget = next_int();
                if (photon_dsa_budget < 0) throw std::invalid_argument("--photon-dsa-budget must be >= 0");
            }
            else if (a == "--photon-dsa-turn-budget") {
                photon_dsa_turn_budget = next_int();
                if (photon_dsa_turn_budget < 0) throw std::invalid_argument("--photon-dsa-turn-budget must be >= 0");
            }
            else if (a == "--photon-dsa-max-coh") {
                photon_dsa_max_coh = next_int();
                if (photon_dsa_max_coh < 1) throw std::invalid_argument("--photon-dsa-max-coh must be >= 1");
            }
            else if (a == "--photon-comp-bias") {
                const std::string value = next();
                size_t parsed = 0;
                const float bias = std::stof(value, &parsed);
                if (parsed != value.size()) throw std::invalid_argument("Invalid float for --photon-comp-bias");
                if (!std::isfinite(bias) || bias < 0.0f) throw std::invalid_argument("--photon-comp-bias must be finite and >= 0");
                photon_comp_bias = bias;
            }
            else if (a == "--photon-dsa-debug") photon_dsa_debug = true;
            else if (a == "--vram-kv-cap") ecfg.vram_kv_cap_override = std::stoi(next());
            else if (a == "--vram-arena-mib") ecfg.vram_arena_mib = static_cast<size_t>(std::stoull(next()));
            else if (a == "--max-context") scfg.max_context_override = std::stoi(next());
            else if (a == "--cap-max-tokens") scfg.cap_max_tokens = std::stoi(next());
            else if (a == "--no-vision") scfg.vision_enabled = false;
            else if (a == "--vision-max-attachments") {
                scfg.vision_max_attachments = next_int();
                if (scfg.vision_max_attachments < 1) throw std::invalid_argument("--vision-max-attachments must be >= 1");
            }
            else if (a == "--vision-max-pixels") {
                scfg.vision_max_pixels = std::stoll(next());
                if (scfg.vision_max_pixels < 1024) throw std::invalid_argument("--vision-max-pixels must be >= 1024");
            }
            else if (a == "--vision-min-pixels") {
                scfg.vision_min_pixels = std::stoll(next());
                if (scfg.vision_min_pixels < 1024) throw std::invalid_argument("--vision-min-pixels must be >= 1024");
            }
            else if (a == "--vision-video-side") {
                scfg.vision_video_side = next_int();
                if (scfg.vision_video_side < 32) throw std::invalid_argument("--vision-video-side must be >= 32");
            }
            else if (a == "--vision-video-fps") {
                scfg.vision_video_fps = std::stod(next());
                if (!std::isfinite(scfg.vision_video_fps) || scfg.vision_video_fps < 0.0)
                    throw std::invalid_argument("--vision-video-fps must be finite and >= 0");
            }
            else if (a == "--vision-allow-http") scfg.vision_allow_http = true;
            else if (a == "--vision-allow-local-files") scfg.vision_allow_local_files = true;
            else if (a == "--help" || a == "-h") {
                std::printf("Usage: nefon-serve --model <dir> [--host 127.0.0.1] [--port 8902] "
                            "[--model-id <name>] [--device 0] [--vram-arena-mib 24256] "
                            "[--no-prefix-ring] [--tier2-kv] [--mtp] [--lm-head-lora <dir>] "
                            "[--dfly2 <path.hfd>] [--draft-k 5] [--photon <path.hfp>] [--photon-mode-b] [--photon-threshold 16384] "
                            "[--photon-rolling-kv] [--rolling-kv-tail 65536] "
                            "[--prefill-profile <default|lossless|photon-dsa|photon-dsa-fast>] "
                            "[--photon-dsa|--no-photon-dsa] [--photon-dsa-min-tail <tok>] [--photon-dsa-budget <tiles>] "
                            "[--photon-dsa-turn-budget <tiles>] [--photon-dsa-max-coh <N>] [--photon-comp-bias <float>] [--photon-dsa-debug] "
                            "[--vram-kv-cap <tok>] [--max-context <tok>] [--cap-max-tokens <tok>]\n"
                            "       Multimodal: [--no-vision] [--vision-max-attachments 16] [--vision-max-pixels 589824] "
                            "[--vision-min-pixels 65536] [--vision-video-side 448] [--vision-video-fps 2] "
                            "[--vision-allow-http] [--vision-allow-local-files]\n");
                return 0;
            }
        }

        const bool dsa_profile = prefill_profile == "photon-dsa" || prefill_profile == "photon-dsa-fast";
        const bool photon_rolling_hybrid = ecfg.photon_rolling_kv && ecfg.photon_mode_b &&
                                           ecfg.load_photon && !ecfg.photon_path.empty();
        if (ecfg.photon_rolling_kv && ecfg.alloc_tier2_cold_kv) {
            throw std::invalid_argument("--photon-rolling-kv keeps KV in VRAM; remove --tier2-kv");
        }
        if (ecfg.photon_rolling_kv && (ecfg.photon_mode_b || ecfg.load_photon) && !photon_rolling_hybrid) {
            throw std::invalid_argument(
                "--photon-rolling-kv with --photon requires --photon-mode-b and a nonempty --photon <path.hfp>; Mode A is unsupported");
        }
        if (ecfg.photon_rolling_kv && ecfg.load_dfly2) {
            throw std::invalid_argument("--photon-rolling-kv is not compatible with --dfly2");
        }
        if (dsa_profile && (!ecfg.load_photon || ecfg.photon_path.empty())) {
            throw std::invalid_argument("PHOTON-DSA profiles require a valid --photon <path.hfp> adapter");
        }
        if (dsa_profile && ecfg.photon_mode_b) {
            throw std::invalid_argument("PHOTON-DSA profiles require PHOTON Mode A; remove --photon-mode-b");
        }
        if (prefill_profile == "lossless") {
            if (photon_rolling_hybrid) {
                throw std::invalid_argument("PHOTON rolling hybrid requires learned Mode B prefill; remove --prefill-profile lossless");
            }
            if (photon_dsa == 1) throw std::invalid_argument("lossless profile cannot enable PHOTON-DSA");
            ecfg.load_photon = false;
            ecfg.photon_path.clear();
            ecfg.photon_mode_b = false;
        }
        const char* inherited_dsa_env = std::getenv("HF_PHOTON_DSA");
        const bool inherited_dsa = prefill_profile.empty() && photon_dsa < 0 && inherited_dsa_env &&
                                   std::atoi(inherited_dsa_env) != 0;
        if (photon_rolling_hybrid && inherited_dsa) {
            throw std::invalid_argument("PHOTON-DSA is incompatible with the rolling Mode B adapter path; unset HF_PHOTON_DSA or pass --no-photon-dsa");
        }
        const bool dsa_requested = (dsa_profile && photon_dsa != 0) || photon_dsa == 1 ||
                                   (!ecfg.photon_rolling_kv && inherited_dsa);
        if (!dsa_profile && dsa_requested && (!ecfg.load_photon || ecfg.photon_path.empty())) {
            throw std::invalid_argument("PHOTON-DSA requires a valid --photon <path.hfp> adapter");
        }
        if (!dsa_profile && dsa_requested && ecfg.photon_mode_b) {
            throw std::invalid_argument("PHOTON-DSA supports PHOTON Mode A only; remove --photon-mode-b");
        }

        if (!prefill_profile.empty()) {
            scfg.prefill_profile = prefill_profile;
            ecfg.max_prefill_chunk = 1024;
            if (prefill_profile == "default" || prefill_profile == "lossless") {
                set_env_int("HF_PHOTON_DSA", 0);
                set_env_float("HF_PHOTON_COMP_BIAS", 0.0f);
            } else {
                const bool fast = prefill_profile == "photon-dsa-fast";
                set_env_int("HF_PHOTON_DSA", 1);
                set_env_int("HF_PHOTON_DSA_MIN_TAIL", 12288);
                set_env_int("HF_PHOTON_DSA_BUDGET", fast ? 72 : 108);
                set_env_int("HF_PHOTON_DSA_TURN_BUDGET", fast ? 72 : 108);
                set_env_int("HF_PHOTON_DSA_MAX_COH", fast ? 2 : 3);
                set_env_float("HF_PHOTON_COMP_BIAS", fast ? 2.0f : 2.25f);
            }
        }
        scfg.prefill_chunk = ecfg.max_prefill_chunk;
        if (ecfg.photon_rolling_kv && ecfg.rolling_kv_tail_tokens < ecfg.max_prefill_chunk) {
            throw std::invalid_argument("--rolling-kv-tail must be >= max_prefill_chunk in rolling mode");
        }

        if (scfg.vision_min_pixels > scfg.vision_max_pixels) {
            throw std::invalid_argument("--vision-min-pixels must not exceed --vision-max-pixels");
        }

        if (photon_dsa >= 0) set_env_int("HF_PHOTON_DSA", photon_dsa);
        if (photon_dsa == 0 && photon_comp_bias < 0.0f) set_env_float("HF_PHOTON_COMP_BIAS", 0.0f);
        if (photon_dsa_min_tail >= 0) set_env_int("HF_PHOTON_DSA_MIN_TAIL", photon_dsa_min_tail);
        if (photon_dsa_budget >= 0) set_env_int("HF_PHOTON_DSA_BUDGET", photon_dsa_budget);
        if (photon_dsa_turn_budget >= 0) set_env_int("HF_PHOTON_DSA_TURN_BUDGET", photon_dsa_turn_budget);
        if (photon_dsa_max_coh >= 0) set_env_int("HF_PHOTON_DSA_MAX_COH", photon_dsa_max_coh);
        if (photon_comp_bias >= 0.0f) set_env_float("HF_PHOTON_COMP_BIAS", photon_comp_bias);
        if (photon_dsa_debug && setenv("HF_PHOTON_DSA_DEBUG", "1", 1) != 0) {
            throw std::runtime_error("Unable to set HF_PHOTON_DSA_DEBUG");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 2;
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    try {
        Qwen4Tokenizer tok;
        tok.load(model_dir);

        HyperFoldEngine engine;
        engine.init(model_dir, ecfg);

        scfg.model_dir = model_dir;
        OpenAiHttpServer server(engine, tok, scfg);
        g_server = &server;
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
