#include "decoder.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace nova {

Tensor layer_norm(const Tensor& input, float epsilon) {
    if (input.shape().size() != 2 || epsilon <= 0.0f)
        throw std::runtime_error("Layer normalization requires a 2D tensor and positive epsilon.");
    const size_t rows = input.shape()[0], width = input.shape()[1];
    Tensor output(input.shape(), 0.0f, input.requires_grad());
    for (size_t row = 0; row < rows; ++row) {
        float mean = 0.0f;
        for (size_t col = 0; col < width; ++col) mean += input.at(row * width + col);
        mean /= static_cast<float>(width);
        float variance = 0.0f;
        for (size_t col = 0; col < width; ++col) {
            const float delta = input.at(row * width + col) - mean;
            variance += delta * delta;
        }
        variance /= static_cast<float>(width);
        const float inverse = 1.0f / std::sqrt(variance + epsilon);
        for (size_t col = 0; col < width; ++col)
            output.at(row * width + col) = (input.at(row * width + col) - mean) * inverse;
    }
    return output;
}

DecoderBlock::DecoderBlock(size_t vocabulary, size_t width, uint32_t seed)
    : embeddings_({vocabulary, width}, 0.0f, true),
      query_(width, width, seed + 1), key_(width, width, seed + 2),
      value_(width, width, seed + 3), output_(width, width, seed + 4) {
    if (vocabulary == 0 || width == 0) throw std::runtime_error("Decoder dimensions must be positive.");
    std::mt19937 rng(seed);
    std::normal_distribution<float> distribution(0.0f, 0.02f);
    for (size_t i = 0; i < embeddings_.size(); ++i) embeddings_.at(i) = distribution(rng);
}

Tensor DecoderBlock::forward(const std::vector<uint32_t>& token_ids) const {
    if (token_ids.empty()) throw std::runtime_error("Decoder input cannot be empty.");
    const size_t width = embeddings_.shape()[1];
    Tensor sequence({token_ids.size(), width}, 0.0f, true);
    for (size_t row = 0; row < token_ids.size(); ++row) {
        if (token_ids[row] >= embeddings_.shape()[0]) throw std::runtime_error("Token ID exceeds embedding vocabulary.");
        for (size_t col = 0; col < width; ++col)
            sequence.at(row * width + col) = embeddings_.at(token_ids[row] * width + col);
    }
    const Tensor normalized = layer_norm(sequence);
    const Tensor attended = causal_self_attention(query_.forward(normalized), key_.forward(normalized), value_.forward(normalized));
    const Tensor projected = output_.forward(attended);
    return add(sequence, projected);
}

Tensor& DecoderBlock::token_embeddings() { return embeddings_; }

} // namespace nova
