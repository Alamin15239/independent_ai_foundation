#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace nova {

Tensor layer_norm(const Tensor& input, float epsilon) {
    return layer_norm_rows(input, epsilon);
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
    std::vector<size_t> rows;
    rows.reserve(token_ids.size());
    for (uint32_t token_id : token_ids) rows.push_back(token_id);
    Tensor sequence = gather_rows(embeddings_, rows);
    const Tensor normalized = layer_norm(sequence);
    const Tensor attended = causal_self_attention(query_.forward(normalized), key_.forward(normalized), value_.forward(normalized));
    const Tensor projected = output_.forward(attended);
    return add(sequence, projected);
}

Tensor& DecoderBlock::token_embeddings() { return embeddings_; }

std::vector<Tensor*> DecoderBlock::parameters() {
    return {&embeddings_, &query_.weights(), &query_.bias(), &key_.weights(), &key_.bias(),
            &value_.weights(), &value_.bias(), &output_.weights(), &output_.bias()};
}

DecoderLanguageModel::DecoderLanguageModel(size_t vocabulary, size_t width, uint32_t seed)
    : block_(vocabulary, width, seed), language_head_(width, vocabulary, seed + 5) {}

Tensor DecoderLanguageModel::forward(const std::vector<uint32_t>& token_ids) const {
    return language_head_.forward(block_.forward(token_ids));
}

float DecoderLanguageModel::train_step(const std::vector<uint32_t>& inputs,
                                       const std::vector<uint32_t>& targets, float learning_rate) {
    if (inputs.empty() || inputs.size() != targets.size() || learning_rate <= 0.0f)
        throw std::runtime_error("Decoder training requires equal non-empty inputs and targets.");
    std::vector<Tensor*> parameters = block_.parameters();
    parameters.push_back(&language_head_.weights());
    parameters.push_back(&language_head_.bias());
    for (Tensor* parameter : parameters) parameter->zero_grad();
    Tensor loss = cross_entropy(forward(inputs), std::vector<size_t>(targets.begin(), targets.end()));
    loss.backward();
    for (Tensor* parameter : parameters)
        for (size_t i = 0; i < parameter->size(); ++i)
            parameter->at(i) -= learning_rate * std::clamp(parameter->grad_at(i), -1.0f, 1.0f);
    return loss.at(0);
}

} // namespace nova
