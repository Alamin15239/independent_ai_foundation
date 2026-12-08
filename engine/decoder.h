#pragma once

#include "transformer.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nova {

Tensor layer_norm(const Tensor& input, float epsilon = 1.0e-5f);

class DecoderBlock {
public:
    DecoderBlock(size_t vocabulary, size_t width, uint32_t seed = 1234);
    Tensor forward(const std::vector<uint32_t>& token_ids) const;
    Tensor& token_embeddings();
    std::vector<Tensor*> parameters();

private:
    Tensor embeddings_;
    Linear query_;
    Linear key_;
    Linear value_;
    Linear output_;
};

class DecoderLanguageModel {
public:
    DecoderLanguageModel(size_t vocabulary, size_t width, uint32_t seed = 1234);
    Tensor forward(const std::vector<uint32_t>& token_ids) const;
    float train_step(const std::vector<uint32_t>& inputs, const std::vector<uint32_t>& targets, float learning_rate);

private:
    DecoderBlock block_;
    Linear language_head_;
};

} // namespace nova
