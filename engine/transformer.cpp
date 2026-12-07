#include "transformer.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace nova {

Linear::Linear(size_t input_size, size_t output_size, uint32_t seed)
    : weights_({input_size, output_size}, 0.0f, true), bias_({1, output_size}, 0.0f, true) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> distribution(0.0f, 1.0f / std::sqrt(static_cast<float>(input_size)));
    for (size_t i = 0; i < weights_.size(); ++i) weights_.at(i) = distribution(rng);
}

Tensor Linear::forward(const Tensor& input) const {
    if (input.shape().size() != 2 || input.shape()[1] != weights_.shape()[0])
        throw std::runtime_error("Linear input shape does not match layer width.");
    Tensor projected = matmul(input, weights_);
    return add_row_bias(projected, bias_);
}

Tensor& Linear::weights() { return weights_; }
Tensor& Linear::bias() { return bias_; }

Tensor causal_self_attention(const Tensor& query, const Tensor& key, const Tensor& value) {
    if (query.shape().size() != 2 || key.shape() != query.shape() || value.shape() != query.shape())
        throw std::runtime_error("Causal attention requires equal 2D query, key, and value shapes.");
    const size_t sequence = query.shape()[0], width = query.shape()[1];
    Tensor scores = matmul(query, transpose(key));
    const float scale = 1.0f / std::sqrt(static_cast<float>(width));
    for (size_t i = 0; i < sequence; ++i)
        for (size_t j = 0; j < sequence; ++j) {
            scores.at(i * sequence + j) *= scale;
            if (j > i) scores.at(i * sequence + j) = -1.0e9f;
        }
    Tensor probabilities = softmax_rows(scores);
    return matmul(probabilities, value);
}

} // namespace nova
