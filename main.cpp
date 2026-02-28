#include "inference_wrapper.h"
#include <iostream>

int main() {

    std::string model =
        std::string(getenv("HOME")) +
        "/models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf";

    int threads = 2;
    int ctx = 512;
    std::string prompt = "Hello";

    try {
        InferenceWrapper infer(threads, ctx);
        infer.load_model(model);
        infer.generate(prompt);
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}