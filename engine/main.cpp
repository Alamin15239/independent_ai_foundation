#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nova {
constexpr uint32_t kVersion = 1;
constexpr uint32_t kUnk = 0;
constexpr uint32_t kBos = 1;
constexpr uint32_t kEos = 2;
constexpr uint32_t kMaxVocab = 4096;
constexpr char kMagic[8] = {'N','O','V','A','N','V','M','1'};

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t n = 0;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; n = 4; }
        else { out.push_back(0xFFFD); ++i; continue; }
        if (i + n > s.size()) { out.push_back(0xFFFD); break; }
        bool valid = true;
        for (size_t j = 1; j < n; ++j) {
            const unsigned char d = static_cast<unsigned char>(s[i+j]);
            if ((d & 0xC0) != 0x80) { valid = false; break; }
            cp = (cp << 6) | (d & 0x3F);
        }
        if (!valid) { out.push_back(0xFFFD); ++i; continue; }
        out.push_back(cp);
        i += n;
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else append_utf8(out, 0xFFFD);
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open text file: " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

uint64_t fnv1a64(const std::string& text) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char byte : text) {
        hash ^= byte;
        hash *= 1099511628211ull;
    }
    return hash;
}

struct Tokenizer {
    std::vector<uint32_t> id_to_cp;
    std::unordered_map<uint32_t, uint32_t> cp_to_id;

    void build(const std::vector<uint32_t>& text) {
        cp_to_id.clear();
        id_to_cp = {0xFFFD, 0x0002, 0x0003}; // UNK, BOS, EOS sentinel code points
        for (uint32_t cp : text) {
            if (cp_to_id.find(cp) == cp_to_id.end()) {
                if (id_to_cp.size() >= kMaxVocab)
                    throw std::runtime_error("Vocabulary exceeds safety cap of 4096 code points.");
                const uint32_t id = static_cast<uint32_t>(id_to_cp.size());
                cp_to_id.emplace(cp, id);
                id_to_cp.push_back(cp);
            }
        }
        cp_to_id.clear();
        for (uint32_t i = 0; i < id_to_cp.size(); ++i) {
            if (i >= 3) cp_to_id[id_to_cp[i]] = i;
        }
    }

    std::vector<uint32_t> encode(const std::vector<uint32_t>& cps, bool add_special_tokens = true) const {
        std::vector<uint32_t> ids;
        ids.reserve(cps.size() + (add_special_tokens ? 2 : 0));
        if (add_special_tokens) ids.push_back(kBos);
        for (uint32_t cp : cps) {
            auto it = cp_to_id.find(cp);
            ids.push_back(it == cp_to_id.end() ? kUnk : it->second);
        }
        if (add_special_tokens) ids.push_back(kEos);
        return ids;
    }
};

struct Model {
    uint32_t vocab = 0;
    std::vector<float> weights;
    std::vector<float> bias;

    explicit Model(uint32_t v = 0) : vocab(v), weights(static_cast<size_t>(v)*v, 0.0f), bias(v, 0.0f) {}

    float train_pair(uint32_t prev, uint32_t target, float lr) {
        const size_t base = static_cast<size_t>(prev) * vocab;
        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j < vocab; ++j)
            max_logit = std::max(max_logit, weights[base+j] + bias[j]);

        double denom = 0.0;
        for (uint32_t j = 0; j < vocab; ++j)
            denom += std::exp(static_cast<double>(weights[base+j] + bias[j] - max_logit));

        const double log_denom = std::log(denom) + max_logit;
        const float loss = static_cast<float>(log_denom - (weights[base+target] + bias[target]));

        for (uint32_t j = 0; j < vocab; ++j) {
            const float p = static_cast<float>(std::exp(static_cast<double>(weights[base+j] + bias[j] - max_logit)) / denom);
            const float grad = p - (j == target ? 1.0f : 0.0f);
            weights[base+j] -= lr * grad;
            bias[j] -= lr * 0.05f * grad;
        }
        return loss;
    }

    uint32_t predict_argmax(uint32_t prev, bool allow_eos = true) const {
        if (prev >= vocab) throw std::runtime_error("Previous token is outside the model vocabulary.");
        const size_t base = static_cast<size_t>(prev) * vocab;
        uint32_t best = kEos;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j < vocab; ++j) {
            if (j == kUnk || j == kBos || (!allow_eos && j == kEos)) continue;
            const float logit = weights[base+j] + bias[j];
            if (logit > best_logit) { best_logit = logit; best = j; }
        }
        return best;
    }

    uint32_t sample(uint32_t prev, float temperature, std::mt19937& rng, bool allow_eos = true) const {
        if (prev >= vocab) throw std::runtime_error("Previous token is outside the model vocabulary.");
        const size_t base = static_cast<size_t>(prev) * vocab;
        std::vector<double> probs(vocab);
        double sum = 0.0;
        const float t = std::max(0.05f, temperature);
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j < vocab; ++j) {
            if (j == kUnk || j == kBos || (!allow_eos && j == kEos)) continue;
            mx = std::max(mx, (weights[base+j] + bias[j]) / t);
        }
        for (uint32_t j = 0; j < vocab; ++j) {
            if (j == kUnk || j == kBos || (!allow_eos && j == kEos)) continue;
            probs[j] = std::exp(static_cast<double>((weights[base+j] + bias[j]) / t - mx));
            sum += probs[j];
        }
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng);
        for (uint32_t j = 0; j < vocab; ++j) {
            r -= probs[j];
            if (r <= 0.0) return j;
        }
        return predict_argmax(prev, allow_eos);
    }
};

double evaluate_loss(const Model& model, const std::vector<uint32_t>& ids, size_t begin, size_t end) {
    if (begin >= end || end > ids.size() - 1) return 0.0;
    double total = 0.0;
    for (size_t i = begin; i < end; ++i) {
        const size_t base = static_cast<size_t>(ids[i]) * model.vocab;
        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t j = 0; j < model.vocab; ++j)
            max_logit = std::max(max_logit, model.weights[base+j] + model.bias[j]);
        double denom = 0.0;
        for (uint32_t j = 0; j < model.vocab; ++j)
            denom += std::exp(static_cast<double>(model.weights[base+j] + model.bias[j] - max_logit));
        total += std::log(denom) + max_logit - (model.weights[base+ids[i+1]] + model.bias[ids[i+1]]);
    }
    return total / static_cast<double>(end - begin);
}

void save_model(const std::string& path, const Tokenizer& tok, const Model& model) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot create model file: " + path);
    f.write(kMagic, sizeof(kMagic));
    f.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
    f.write(reinterpret_cast<const char*>(&model.vocab), sizeof(model.vocab));
    for (uint32_t cp : tok.id_to_cp) f.write(reinterpret_cast<const char*>(&cp), sizeof(cp));
    f.write(reinterpret_cast<const char*>(model.weights.data()), static_cast<std::streamsize>(model.weights.size()*sizeof(float)));
    f.write(reinterpret_cast<const char*>(model.bias.data()), static_cast<std::streamsize>(model.bias.size()*sizeof(float)));
    if (!f) throw std::runtime_error("Failed while writing model file.");
}

void load_model(const std::string& path, Tokenizer& tok, Model& model) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open model file: " + path);
    char magic[8]{};
    uint32_t version = 0, vocab = 0;
    f.read(magic, sizeof(magic));
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    f.read(reinterpret_cast<char*>(&vocab), sizeof(vocab));
    if (!f || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 || version != kVersion)
        throw std::runtime_error("Invalid or unsupported NOVA model file.");
    if (vocab < 3 || vocab > kMaxVocab) throw std::runtime_error("Model vocabulary size is invalid.");
    tok.id_to_cp.resize(vocab);
    tok.cp_to_id.clear();
    for (uint32_t i = 0; i < vocab; ++i) {
        f.read(reinterpret_cast<char*>(&tok.id_to_cp[i]), sizeof(uint32_t));
        if (i >= 3) tok.cp_to_id[tok.id_to_cp[i]] = i;
    }
    if (tok.id_to_cp[kUnk] != 0xFFFD || tok.id_to_cp[kBos] != 0x0002 || tok.id_to_cp[kEos] != 0x0003)
        throw std::runtime_error("Model tokenizer sentinel table is invalid.");
    model = Model(vocab);
    f.read(reinterpret_cast<char*>(model.weights.data()), static_cast<std::streamsize>(model.weights.size()*sizeof(float)));
    f.read(reinterpret_cast<char*>(model.bias.data()), static_cast<std::streamsize>(model.bias.size()*sizeof(float)));
    if (!f) throw std::runtime_error("Model file is truncated or corrupt.");
}

void train(const std::string& text_path, const std::string& model_path, int epochs, float lr) {
    const auto raw = read_text(text_path);
    const auto cps = decode_utf8(raw);
    if (cps.size() < 2) throw std::runtime_error("Training text must contain at least two characters.");
    Tokenizer tok;
    tok.build(cps);
    const auto ids = tok.encode(cps);
    Model model(static_cast<uint32_t>(tok.id_to_cp.size()));
    const size_t pair_count = ids.size() - 1;
    const size_t validation_count = pair_count > 1 ? std::max<size_t>(1, pair_count / 10) : 0;
    const size_t train_end = pair_count - validation_count;

    std::cout << "Vocabulary: " << model.vocab << " code points\n";
    std::cout << "Training pairs per epoch: " << train_end << "\n";
    std::cout << "Validation pairs per epoch: " << validation_count << "\n";
    std::mt19937 rng(12345);
    for (int e = 1; e <= epochs; ++e) {
        double total = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < train_end; ++i) {
            total += model.train_pair(ids[i], ids[i+1], lr);
            ++count;
        }
        std::cout << "Epoch " << e << "/" << epochs
                  << " | loss " << std::fixed << std::setprecision(4)
                  << (total / static_cast<double>(count))
                  << " | val " << evaluate_loss(model, ids, train_end, pair_count) << "\n";
    }
    save_model(model_path, tok, model);
    std::ofstream metadata(model_path + ".meta", std::ios::trunc);
    if (!metadata) throw std::runtime_error("Cannot create model metadata file: " + model_path + ".meta");
    metadata << "format_version=1\n"
             << "corpus_path=" << text_path << "\n"
             << "corpus_fnv1a64=" << fnv1a64(raw) << "\n"
             << "corpus_code_points=" << cps.size() << "\n"
             << "vocabulary=" << model.vocab << "\n"
             << "epochs=" << epochs << "\n"
             << "learning_rate=" << lr << "\n"
             << "training_pairs=" << train_end << "\n"
             << "validation_pairs=" << validation_count << "\n"
             << "final_validation_loss=" << evaluate_loss(model, ids, train_end, pair_count) << "\n";
    if (!metadata) throw std::runtime_error("Failed while writing model metadata file.");
    std::cout << "Saved model: " << model_path << "\n";
    std::cout << "Saved metadata: " << model_path << ".meta\n";
}

std::string generate_text(const std::string& model_path, const std::string& prompt, int count,
                          float temperature, int64_t seed = -1) {
    Tokenizer tok;
    Model model;
    load_model(model_path, tok, model);
    const auto prompt_ids = tok.encode(decode_utf8(prompt), false);
    uint32_t prev = prompt_ids.empty() ? kBos : prompt_ids.back();
    std::string output = prompt;
    std::mt19937 rng(seed >= 0 ? static_cast<uint32_t>(seed) : std::random_device{}());
    int generated = 0;
    for (int i = 0; i < count; ++i) {
        const uint32_t next = model.sample(prev, temperature, rng, generated > 0);
        if (next == kEos) {
            if (generated == 0) continue;
            break;
        }
        if (next >= 3) append_utf8(output, tok.id_to_cp[next]);
        ++generated;
        prev = next;
    }
    return output;
}

void generate(const std::string& model_path, const std::string& prompt, int count,
              float temperature, int64_t seed = -1) {
    std::cout << generate_text(model_path, prompt, count, temperature, seed) << "\n";
}
} // namespace nova

#ifndef NOVA_NO_MAIN
int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "NOVA — independent AI foundation, milestone 0\n"
                      << "Usage:\n"
                      << "  nova train <text-file> <model-file> [epochs] [learning-rate]\n"
                      << "  nova generate <model-file> [prompt] [new-tokens] [temperature] [seed]\n";
            return 2;
        }
        const std::string command = argv[1];
        if (command == "train") {
            if (argc < 4) throw std::runtime_error("train requires <text-file> and <model-file>.");
            const int epochs = argc > 4 ? std::max(1, std::stoi(argv[4])) : 20;
            const float lr = argc > 5 ? std::stof(argv[5]) : 0.08f;
            if (!(lr > 0.0f && lr <= 1.0f)) throw std::runtime_error("Learning rate must be > 0 and <= 1.");
            nova::train(argv[2], argv[3], epochs, lr);
        } else if (command == "generate") {
            if (argc < 3) throw std::runtime_error("generate requires <model-file>.");
            const std::string prompt = argc > 3 ? argv[3] : "";
            const int count = argc > 4 ? std::max(1, std::stoi(argv[4])) : 200;
            const float temp = argc > 5 ? std::stof(argv[5]) : 0.8f;
            const int64_t seed = argc > 6 ? std::stoll(argv[6]) : -1;
            if (!(temp > 0.0f && temp <= 5.0f)) throw std::runtime_error("Temperature must be > 0 and <= 5.");
            nova::generate(argv[2], prompt, count, temp, seed);
        } else {
            throw std::runtime_error("Unknown command: " + command);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
#endif
