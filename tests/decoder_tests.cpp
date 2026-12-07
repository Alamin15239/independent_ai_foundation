#include "../engine/decoder.h"

#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    nova::Tensor input({2, 3}, 0.0f, false);
    input.at(0) = 1.0f;
    input.at(1) = 2.0f;
    input.at(2) = 3.0f;
    input.at(3) = -2.0f;
    input.at(4) = 0.0f;
    input.at(5) = 2.0f;
    const nova::Tensor normalized = nova::layer_norm(input);
    assert(normalized.shape() == std::vector<size_t>({2, 3}));
    for (size_t row = 0; row < 2; ++row) {
        float mean = 0.0f;
        for (size_t col = 0; col < 3; ++col) mean += normalized.at(row * 3 + col);
        assert(std::fabs(mean) < 1e-4f);
    }

    nova::DecoderBlock block(8, 4, 99);
    const nova::Tensor output = block.forward({1, 2, 3});
    assert(output.shape() == std::vector<size_t>({3, 4}));
    bool nonzero = false;
    for (float value : output.data()) if (std::fabs(value) > 1e-7f) nonzero = true;
    assert(nonzero);
    std::puts("Decoder tests passed: layer normalization and decoder block shapes.");
}
