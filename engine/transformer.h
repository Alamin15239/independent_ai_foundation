#pragma once

#include "tensor.h"

#include <cstddef>
#include <cstdint>

namespace nova {

class Linear {
public:
    Linear(size_t input_size, size_t output_size, uint32_t seed = 1234);
    Tensor forward(const Tensor& input) const;
    Tensor& weights();
    Tensor& bias();

private:
    Tensor weights_;
    Tensor bias_;
};

Tensor causal_self_attention(const Tensor& query, const Tensor& key, const Tensor& value);

} // namespace nova
