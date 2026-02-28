#pragma once

#include <string>
#include <vector>
#include <chrono>
#include "llama.h"

struct TokenTiming {
    llama_token token;
    double latency_ms;
};

class InferenceWrapper {
public:
    InferenceWrapper(int threads, int max_context);
    ~InferenceWrapper();

    void load_model(const std::string& model_path);
    void generate(const std::string& prompt);

private:
    size_t read_rss_kb();

    int n_threads;
    int max_ctx;

    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;

    std::chrono::steady_clock::time_point process_start;
    bool first_token_seen = false;
};