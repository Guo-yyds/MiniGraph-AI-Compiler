#include "mg/ir.h"
#include "mg/utils.h"

#include <fstream>
#include <queue>
#include <unordered_set>

#include "third_party/nlohmann/json.hpp"

namespace mg {
using json = nlohmann::json;

Node *Graph::get(const std::string &n) const
{
    auto it = name2node.find(n);
    if (it == name2node.end())
        return nullptr;
    return it->second;
}

Node *Graph::add_node(std::unique_ptr<Node> nd)
{
    Node *raw = nd.get();
    check(name2node.emplace(raw->name, raw).second, "duplicate node name: " + raw->name);
    nodes.emplace_back(std::move(nd));
    return raw;
}

void Graph::build_use_lists()
{
    for (auto &up : nodes)
        up->users.clear();
    for (auto &up : nodes) {
        for (Node *in : up->inputs) {
            check(in != nullptr, "null input for node " + up->name);
            in->users.push_back(up.get());
        }
    }
}

std::vector<Node *> Graph::topo_sort() const
{
    // Kahn (based on inputs)
    std::unordered_map<Node *, int> indeg;
    for (auto &up : nodes)
        indeg[up.get()] = 0;
    for (auto &up : nodes) {
        for (Node *in : up->inputs)
            indeg[up.get()]++;
    }

    std::queue<Node *> q;
    for (auto &up : nodes) {
        if (indeg[up.get()] == 0)
            q.push(up.get());
    }

    std::vector<Node *> order;
    order.reserve(nodes.size());
    while (!q.empty()) {
        Node *u = q.front();
        q.pop();
        order.push_back(u);
        // find users by scanning (or rely on users list if built); do scan to be
        // robust
        for (auto &vp : nodes) {
            Node *v = vp.get();
            for (Node *in : v->inputs) {
                if (in == u) {
                    indeg[v]--;
                    if (indeg[v] == 0)
                        q.push(v);
                }
            }
        }
    }

    check(order.size() == nodes.size(), "graph has cycle or disconnected nodes not handled");
    return order;
}

OpType op_from_string(const std::string &s)
{
    if (s == "Input")
        return OpType::Input;
    if (s == "Const")
        return OpType::Const;
    if (s == "MatMul")
        return OpType::MatMul;
    if (s == "AddBias")
        return OpType::AddBias;
    if (s == "Relu")
        return OpType::Relu;
    if (s == "FusedMatMulAddBias")
        return OpType::FusedMatMulAddBias;
    if (s == "FusedMatMulAddBiasRelu")
        return OpType::FusedMatMulAddBiasRelu;
    throw std::runtime_error("unknown op: " + s);
}

std::string op_to_string(OpType op)
{
    switch (op) {
        case OpType::Input:
            return "Input";
        case OpType::Const:
            return "Const";
        case OpType::MatMul:
            return "MatMul";
        case OpType::AddBias:
            return "AddBias";
        case OpType::Relu:
            return "Relu";
        case OpType::FusedMatMulAddBias:
            return "FusedMatMulAddBias";
        case OpType::FusedMatMulAddBiasRelu:
            return "FusedMatMulAddBiasRelu";
    }
    return "Unknown";
}

Graph load_graph_json(const std::string &path)
{
    std::ifstream ifs(path);
    check(ifs.good(), "cannot open json: " + path);

    json j;
    ifs >> j;

    Graph g;
    g.name = j.value("name", "unnamed");

    // 先创建所有节点
    for (auto &jn : j["nodes"]) {
        auto nd = std::make_unique<Node>();
        nd->name = jn.at("name").get<std::string>();
        nd->op = op_from_string(jn.at("op").get<std::string>());

        nd->meta.shape = jn.value("shape", std::vector<int>{});
        nd->meta.dtype = DType::F32;

        g.add_node(std::move(nd));
    }

    // 再连 inputs
    for (auto &jn : j["nodes"]) {
        std::string name = jn.at("name").get<std::string>();
        Node *nd = g.get(name);
        for (auto &in_name : jn.value("inputs", std::vector<std::string>{})) {
            Node *in = g.get(in_name);
            check(in != nullptr, "missing input node: " + in_name + " for " + name);
            nd->inputs.push_back(in);
        }
    }

    // inputs/outputs
    for (auto &in_name : j.value("inputs", std::vector<std::string>{})) {
        Node *in = g.get(in_name);
        check(in != nullptr, "missing graph input: " + in_name);
        g.inputs.push_back(in);
    }
    for (auto &out_name : j.value("outputs", std::vector<std::string>{})) {
        Node *out = g.get(out_name);
        check(out != nullptr, "missing graph output: " + out_name);
        g.outputs.push_back(out);
    }

    g.build_use_lists();
    return g;
}

} // namespace mg