#include "tensor.h"

#include <algorithm>
#include <functional>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace nova {

struct Tensor::Node {
    std::vector<size_t> shape;
    std::vector<float> data;
    std::vector<float> grad;
    bool requires_grad = false;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward;
};

static size_t element_count(const std::vector<size_t>& shape) {
    if (shape.empty()) throw std::runtime_error("Tensor shape cannot be empty.");
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

Tensor::Tensor(std::vector<size_t> shape, float value, bool requires_grad)
    : node_(std::make_shared<Node>()) {
    node_->shape = std::move(shape);
    node_->data.assign(element_count(node_->shape), value);
    node_->grad.assign(node_->data.size(), 0.0f);
    node_->requires_grad = requires_grad;
}

Tensor::Tensor(std::shared_ptr<Node> node) : node_(std::move(node)) {}

const std::vector<size_t>& Tensor::shape() const {
    if (!node_) throw std::runtime_error("Tensor is uninitialized.");
    return node_->shape;
}

size_t Tensor::size() const { return node_ ? node_->data.size() : 0; }

float& Tensor::at(size_t index) {
    if (!node_ || index >= node_->data.size()) throw std::out_of_range("Tensor index out of range.");
    return node_->data[index];
}

float Tensor::at(size_t index) const {
    if (!node_ || index >= node_->data.size()) throw std::out_of_range("Tensor index out of range.");
    return node_->data[index];
}

float Tensor::grad_at(size_t index) const {
    if (!node_ || index >= node_->grad.size()) throw std::out_of_range("Tensor gradient index out of range.");
    return node_->grad[index];
}

void Tensor::zero_grad() {
    if (node_) std::fill(node_->grad.begin(), node_->grad.end(), 0.0f);
}

bool Tensor::requires_grad() const { return node_ && node_->requires_grad; }
const std::vector<float>& Tensor::data() const { return node_->data; }
const std::vector<float>& Tensor::grad() const { return node_->grad; }

void Tensor::backward() {
    if (!node_) throw std::runtime_error("Cannot backpropagate an uninitialized tensor.");
    if (node_->data.size() != 1) throw std::runtime_error("backward() requires a scalar tensor.");
    std::vector<std::shared_ptr<Node>> order;
    std::vector<std::shared_ptr<Node>> visiting;
    std::function<void(const std::shared_ptr<Node>&)> visit = [&](const std::shared_ptr<Node>& current) {
        if (std::find(visiting.begin(), visiting.end(), current) != visiting.end()) return;
        visiting.push_back(current);
        for (const auto& parent : current->parents) visit(parent);
        order.push_back(current);
    };
    visit(node_);
    node_->grad[0] = 1.0f;
    for (auto it = order.rbegin(); it != order.rend(); ++it)
        if ((*it)->backward) (*it)->backward();
}

Tensor add(const Tensor& left, const Tensor& right) {
    if (left.shape() != right.shape()) throw std::runtime_error("Tensor add requires equal shapes.");
    auto node = std::make_shared<Tensor::Node>();
    node->shape = left.shape();
    node->data.resize(left.size());
    for (size_t i = 0; i < node->data.size(); ++i) node->data[i] = left.at(i) + right.at(i);
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = left.requires_grad() || right.requires_grad();
    node->parents = {left.node_, right.node_};
    node->backward = [node, left_node = left.node_, right_node = right.node_]() {
        if (left_node->requires_grad)
            for (size_t i = 0; i < node->grad.size(); ++i) left_node->grad[i] += node->grad[i];
        if (right_node->requires_grad)
            for (size_t i = 0; i < node->grad.size(); ++i) right_node->grad[i] += node->grad[i];
    };
    return Tensor(node);
}

Tensor add_row_bias(const Tensor& input, const Tensor& bias) {
    if (input.shape().size() != 2 || bias.shape().size() != 2 || bias.shape()[0] != 1 || input.shape()[1] != bias.shape()[1])
        throw std::runtime_error("Row bias requires [rows, width] input and [1, width] bias.");
    const size_t rows = input.shape()[0], cols = input.shape()[1];
    auto node = std::make_shared<Tensor::Node>();
    node->shape = input.shape();
    node->data.resize(input.size());
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) node->data[i * cols + j] = input.at(i * cols + j) + bias.at(j);
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = input.requires_grad() || bias.requires_grad();
    node->parents = {input.node_, bias.node_};
    node->backward = [node, input_node = input.node_, bias_node = bias.node_, rows, cols]() {
        if (input_node->requires_grad)
            for (size_t i = 0; i < node->grad.size(); ++i) input_node->grad[i] += node->grad[i];
        if (bias_node->requires_grad)
            for (size_t j = 0; j < cols; ++j)
                for (size_t i = 0; i < rows; ++i) bias_node->grad[j] += node->grad[i * cols + j];
    };
    return Tensor(node);
}

Tensor matmul(const Tensor& left, const Tensor& right) {
    if (left.shape().size() != 2 || right.shape().size() != 2 || left.shape()[1] != right.shape()[0])
        throw std::runtime_error("Tensor matmul requires compatible 2D shapes.");
    const size_t rows = left.shape()[0], inner = left.shape()[1], cols = right.shape()[1];
    auto node = std::make_shared<Tensor::Node>();
    node->shape = {rows, cols};
    node->data.assign(rows * cols, 0.0f);
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            for (size_t k = 0; k < inner; ++k)
                node->data[i * cols + j] += left.at(i * inner + k) * right.at(k * cols + j);
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = left.requires_grad() || right.requires_grad();
    node->parents = {left.node_, right.node_};
    node->backward = [node, left_node = left.node_, right_node = right.node_, rows, inner, cols]() {
        if (left_node->requires_grad)
            for (size_t i = 0; i < rows; ++i)
                for (size_t k = 0; k < inner; ++k)
                    for (size_t j = 0; j < cols; ++j)
                        left_node->grad[i * inner + k] += node->grad[i * cols + j] * right_node->data[k * cols + j];
        if (right_node->requires_grad)
            for (size_t k = 0; k < inner; ++k)
                for (size_t j = 0; j < cols; ++j)
                    for (size_t i = 0; i < rows; ++i)
                        right_node->grad[k * cols + j] += left_node->data[i * inner + k] * node->grad[i * cols + j];
    };
    return Tensor(node);
}

Tensor relu(const Tensor& input) {
    auto node = std::make_shared<Tensor::Node>();
    node->shape = input.shape();
    node->data.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) node->data[i] = std::max(0.0f, input.at(i));
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = input.requires_grad();
    node->parents = {input.node_};
    node->backward = [node, input_node = input.node_]() {
        if (!input_node->requires_grad) return;
        for (size_t i = 0; i < node->grad.size(); ++i)
            if (input_node->data[i] > 0.0f) input_node->grad[i] += node->grad[i];
    };
    return Tensor(node);
}

Tensor transpose(const Tensor& input) {
    if (input.shape().size() != 2) throw std::runtime_error("Tensor transpose requires a 2D tensor.");
    const size_t rows = input.shape()[0], cols = input.shape()[1];
    auto node = std::make_shared<Tensor::Node>();
    node->shape = {cols, rows};
    node->data.resize(input.size());
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) node->data[j * rows + i] = input.at(i * cols + j);
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = input.requires_grad();
    node->parents = {input.node_};
    node->backward = [node, input_node = input.node_, rows, cols]() {
        if (!input_node->requires_grad) return;
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j) input_node->grad[i * cols + j] += node->grad[j * rows + i];
    };
    return Tensor(node);
}

Tensor softmax_rows(const Tensor& input) {
    if (input.shape().size() != 2) throw std::runtime_error("Tensor softmax_rows requires a 2D tensor.");
    const size_t rows = input.shape()[0], cols = input.shape()[1];
    auto node = std::make_shared<Tensor::Node>();
    node->shape = input.shape();
    node->data.resize(input.size());
    for (size_t i = 0; i < rows; ++i) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < cols; ++j) maximum = std::max(maximum, input.at(i * cols + j));
        float total = 0.0f;
        for (size_t j = 0; j < cols; ++j) {
            node->data[i * cols + j] = std::exp(input.at(i * cols + j) - maximum);
            total += node->data[i * cols + j];
        }
        for (size_t j = 0; j < cols; ++j) node->data[i * cols + j] /= total;
    }
    node->grad.assign(node->data.size(), 0.0f);
    node->requires_grad = input.requires_grad();
    node->parents = {input.node_};
    node->backward = [node, input_node = input.node_, rows, cols]() {
        if (!input_node->requires_grad) return;
        for (size_t i = 0; i < rows; ++i) {
            float weighted = 0.0f;
            for (size_t j = 0; j < cols; ++j) weighted += node->grad[i * cols + j] * node->data[i * cols + j];
            for (size_t j = 0; j < cols; ++j)
                input_node->grad[i * cols + j] += node->data[i * cols + j] * (node->grad[i * cols + j] - weighted);
        }
    };
    return Tensor(node);
}

} // namespace nova
