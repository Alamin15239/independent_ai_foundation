#include "../engine/tensor.h"

#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    nova::Tensor left({1, 2}, 0.0f, true);
    nova::Tensor right({2, 1}, 0.0f, true);
    left.at(0) = 2.0f;
    left.at(1) = -3.0f;
    right.at(0) = 4.0f;
    right.at(1) = 5.0f;
    nova::Tensor product = nova::matmul(left, right);
    nova::Tensor activated = nova::relu(product);
    activated.backward();
    assert(std::fabs(activated.at(0) - 0.0f) < 1e-6f);
    assert(std::fabs(left.grad_at(0)) < 1e-6f);
    assert(std::fabs(left.grad_at(1)) < 1e-6f);
    assert(std::fabs(right.grad_at(0)) < 1e-6f);
    assert(std::fabs(right.grad_at(1)) < 1e-6f);

    left.at(1) = 1.0f;
    product = nova::matmul(left, right);
    product.backward();
    assert(std::fabs(product.at(0) - 13.0f) < 1e-6f);
    assert(std::fabs(left.grad_at(0) - 4.0f) < 1e-6f);
    assert(std::fabs(left.grad_at(1) - 5.0f) < 1e-6f);
    assert(std::fabs(right.grad_at(0) - 2.0f) < 1e-6f);
    assert(std::fabs(right.grad_at(1) - 1.0f) < 1e-6f);
    std::puts("Tensor tests passed: matmul and ReLU gradients.");
}
