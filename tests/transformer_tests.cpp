#include "../engine/transformer.h"

#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    nova::Tensor query({3, 2}, 0.0f, false);
    nova::Tensor key({3, 2}, 0.0f, false);
    nova::Tensor value({3, 2}, 0.0f, false);
    for (size_t i = 0; i < 3; ++i) {
        query.at(i * 2) = key.at(i * 2) = 1.0f;
        query.at(i * 2 + 1) = key.at(i * 2 + 1) = 0.0f;
        value.at(i * 2) = static_cast<float>(i + 1);
        value.at(i * 2 + 1) = 10.0f * static_cast<float>(i + 1);
    }
    const nova::Tensor output = nova::causal_self_attention(query, key, value);
    assert(output.shape() == std::vector<size_t>({3, 2}));
    assert(std::fabs(output.at(0) - 1.0f) < 1e-5f);
    assert(std::fabs(output.at(0 + 1) - 10.0f) < 1e-5f);
    assert(output.at(2) < 3.0f);

    value.at(4) = 1000.0f;
    value.at(5) = 2000.0f;
    const nova::Tensor unchanged_prefix = nova::causal_self_attention(query, key, value);
    assert(std::fabs(unchanged_prefix.at(0) - output.at(0)) < 1e-5f);
    assert(std::fabs(unchanged_prefix.at(1) - output.at(1)) < 1e-5f);

    nova::Linear layer(2, 3, 7);
    const nova::Tensor projected = layer.forward(query);
    assert(projected.shape() == std::vector<size_t>({3, 3}));
    std::puts("Transformer tests passed: causal masking and linear projection.");
}
