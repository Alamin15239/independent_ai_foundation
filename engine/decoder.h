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

private:
    Tensor embeddings_;
    Linear query_;
    Linear key_;
    Linear value_;
    Linear output_;
};

} // namespace nova
