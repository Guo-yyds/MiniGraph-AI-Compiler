#pragma once
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace mg {

enum class DType { F32 };
enum class OpType { Input, Const, MatMul, AddBias, Relu, FusedMatMulAddBias, FusedMatMulAddBiasRelu };

struct TensorMeta {
    std::vector<int> shape;
    DType dtype{DType::F32};
};

struct Node {
    std::string name;
    OpType op{OpType::Input};
    std::vector<Node *> inputs;
    std::vector<Node *> users; // use list
    TensorMeta meta;

    // attrs: 这里先不做复杂 map，演示用
    // Const 节点可扩展存储常量数据

    bool is_dead{false};
};

struct Graph {
    std::string name;
    std::vector<std::unique_ptr<Node>> nodes; // owning
    std::vector<Node *> inputs;
    std::vector<Node *> outputs;

    std::unordered_map<std::string, Node *> name2node;

    Node *get(const std::string &n) const;
    Node *add_node(std::unique_ptr<Node> nd);
    void build_use_lists();
    std::vector<Node *> topo_sort() const;
};

OpType op_from_string(const std::string &s);
std::string op_to_string(OpType op);

Graph load_graph_json(const std::string &path);

} // namespace mg