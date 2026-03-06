#pragma once
#include "mg/ir.h"
#include <unordered_map>
#include <vector>
#include <string>

namespace mg {

struct Tensor {
    TensorMeta meta;
    std::vector<float> data; // f32 only

    static size_t numel(const std::vector<int> &shape);
    void resize_like(const TensorMeta &m);
    float *ptr() { return data.data(); }
    const float *ptr() const { return data.data(); }
};

struct ExecutionContext {
    std::unordered_map<std::string, Tensor> tensors;
};

class Executor {
  public:
    explicit Executor(Graph &g);

    // 为 inputs 填数据
    void set_input(const std::string &name, const Tensor &t);

    // 执行并返回 outputs
    std::vector<Tensor> run();

  private:
    Graph &g_;
    std::vector<Node *> order_;
    ExecutionContext ctx_;

    void eval_node(Node *n);
};

} // namespace mg