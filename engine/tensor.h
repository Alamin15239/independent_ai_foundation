#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace nova {

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<size_t> shape, float value = 0.0f, bool requires_grad = false);

    const std::vector<size_t>& shape() const;
    size_t size() const;
    float& at(size_t index);
    float at(size_t index) const;
    float grad_at(size_t index) const;
    void zero_grad();
    void backward();

    bool requires_grad() const;
    const std::vector<float>& data() const;
    const std::vector<float>& grad() const;

private:
    struct Node;
    std::shared_ptr<Node> node_;
    explicit Tensor(std::shared_ptr<Node> node);
    friend Tensor add(const Tensor&, const Tensor&);
    friend Tensor add_row_bias(const Tensor&, const Tensor&);
    friend Tensor matmul(const Tensor&, const Tensor&);
    friend Tensor relu(const Tensor&);
    friend Tensor transpose(const Tensor&);
    friend Tensor softmax_rows(const Tensor&);
    friend Tensor gather_rows(const Tensor&, const std::vector<size_t>&);
    friend Tensor layer_norm_rows(const Tensor&, float);
    friend Tensor cross_entropy(const Tensor&, const std::vector<size_t>&);
};

Tensor add(const Tensor& left, const Tensor& right);
Tensor add_row_bias(const Tensor& input, const Tensor& bias);
Tensor matmul(const Tensor& left, const Tensor& right);
Tensor relu(const Tensor& input);
Tensor transpose(const Tensor& input);
Tensor softmax_rows(const Tensor& input);
Tensor gather_rows(const Tensor& input, const std::vector<size_t>& rows);
Tensor layer_norm_rows(const Tensor& input, float epsilon = 1.0e-5f);
Tensor cross_entropy(const Tensor& logits, const std::vector<size_t>& targets);

} // namespace nova
