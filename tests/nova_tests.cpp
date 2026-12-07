#define NOVA_NO_MAIN
#include "../engine/main.cpp"

#include <cassert>
#include <cstdio>
#include <fstream>

int main() {
    const std::string text = "Independent AI learns.";
    const std::string path = "tests\\roundtrip.nvm";
    nova::Tokenizer tokenizer;
    tokenizer.build(nova::decode_utf8(text));
    const auto ids = tokenizer.encode(nova::decode_utf8(text));
    nova::Model model(static_cast<uint32_t>(tokenizer.id_to_cp.size()));
    for (int epoch = 0; epoch < 40; ++epoch)
        for (size_t i = 0; i + 1 < ids.size(); ++i)
            model.train_pair(ids[i], ids[i + 1], 0.08f);

    nova::save_model(path, tokenizer, model);
    nova::Tokenizer loaded_tokenizer;
    nova::Model loaded_model;
    nova::load_model(path, loaded_tokenizer, loaded_model);
    assert(loaded_model.vocab == model.vocab);
    assert(loaded_tokenizer.id_to_cp == tokenizer.id_to_cp);
    assert(loaded_model.weights == model.weights);
    assert(loaded_model.bias == model.bias);

    const std::string first = nova::generate_text(path, "Independent", 20, 0.8f, 1234);
    const std::string second = nova::generate_text(path, "Independent", 20, 0.8f, 1234);
    assert(first == second);
    assert(first.size() > std::string("Independent").size());

    const std::string corrupt_path = "tests\\corrupt.nvm";
    {
        std::ifstream input(path, std::ios::binary);
        std::ofstream output(corrupt_path, std::ios::binary);
        output << input.rdbuf();
    }
    {
        std::ofstream truncate(corrupt_path, std::ios::binary | std::ios::trunc);
        truncate << "NOVA";
    }
    bool rejected = false;
    try {
        nova::Tokenizer unused_tokenizer;
        nova::Model unused_model;
        nova::load_model(corrupt_path, unused_tokenizer, unused_model);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    assert(rejected);

    const auto context = tokenizer.encode({static_cast<uint32_t>('I')}, false);
    assert(context.size() == 1);
    const uint32_t predicted = loaded_model.predict_argmax(context[0], false);
    assert(predicted == tokenizer.cp_to_id.at(static_cast<uint32_t>('n')));
    std::remove(path.c_str());
    std::remove(corrupt_path.c_str());
    std::puts("NOVA tests passed: save/load, next-character, deterministic generation, corrupt-model rejection.");
}
