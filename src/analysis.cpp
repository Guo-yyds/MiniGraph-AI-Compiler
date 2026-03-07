#include "mg/analysis.h"

namespace mg {

static bool has_shape(const Node *n) { return n && !n->meta.shape.empty(); }

VerifyResult verify_graph(const Graph &g)
{
    // 1) outputs 不能为空，且都非空指针
    for (auto *out : g.outputs) {
        if (out == nullptr) {
            return {false, "graph has null output node"};
        }
    }

    // 2) 每个节点的输入指针不能为空
    for (const auto &uptr : g.nodes) {
        const Node *n = uptr.get();
        if (!n) {
            return {false, "graph has null node"};
        }

        for (auto *in : n->inputs) {
            if (in == nullptr) {
                return {false, "node " + n->name + " has null input"};
            }
        }

        // 3) 检查输入个数
        switch (n->op) {
            case OpType::Input:
            case OpType::Const:
                if (!n->inputs.empty()) {
                    return {false, n->name + ": Input/Const should have 0 inputs"};
                }
                break;

            case OpType::MatMul:
                if (n->inputs.size() != 2) {
                    return {false, n->name + ": MatMul should have 2 inputs"};
                }
                break;

            case OpType::AddBias:
                if (n->inputs.size() != 2) {
                    return {false, n->name + ": AddBias should have 2 inputs"};
                }
                break;

            case OpType::Relu:
                if (n->inputs.size() != 1) {
                    return {false, n->name + ": Relu should have 1 input"};
                }
                break;

            case OpType::FusedMatMulAddBias:
                if (n->inputs.size() != 3) {
                    return {false, n->name + ": FusedMatMulAddBias should have 3 inputs"};
                }
                break;
        }
    }

    return {true, ""};
}

bool infer_shapes(Graph &g, std::string *err)
{
    // 假设图基本可 topo_sort；如果你还不想依赖 topo_sort，也可以直接 for nodes
    auto order = g.topo_sort();

    for (auto *n : order) {
        if (n == nullptr) {
            if (err)
                *err = "topo_sort returned null node";
            return false;
        }

        switch (n->op) {
            case OpType::Input:
            case OpType::Const:
                // 这两类节点默认 shape 已由 JSON 读入
                if (!has_shape(n)) {
                    if (err)
                        *err = n->name + ": Input/Const missing shape";
                    return false;
                }
                break;

            case OpType::MatMul: {
                Node *a = n->inputs[0];
                Node *b = n->inputs[1];
                if (!has_shape(a) || !has_shape(b)) {
                    if (err)
                        *err = n->name + ": MatMul input missing shape";
                    return false;
                }
                if (a->meta.shape.size() != 2 || b->meta.shape.size() != 2) {
                    if (err)
                        *err = n->name + ": MatMul requires 2D inputs";
                    return false;
                }

                int M = a->meta.shape[0];
                int K1 = a->meta.shape[1];
                int K2 = b->meta.shape[0];
                int N = b->meta.shape[1];

                if (K1 != K2) {
                    if (err)
                        *err = n->name + ": MatMul shape mismatch";
                    return false;
                }

                n->meta.shape = {M, N};
                break;
            }

            case OpType::AddBias: {
                Node *x = n->inputs[0];
                Node *bias = n->inputs[1];
                if (!has_shape(x) || !has_shape(bias)) {
                    if (err)
                        *err = n->name + ": AddBias input missing shape";
                    return false;
                }
                if (x->meta.shape.size() != 2 || bias->meta.shape.size() != 1) {
                    if (err)
                        *err = n->name + ": AddBias requires [M,N] + [N]";
                    return false;
                }
                if (x->meta.shape[1] != bias->meta.shape[0]) {
                    if (err)
                        *err = n->name + ": AddBias shape mismatch";
                    return false;
                }

                n->meta.shape = x->meta.shape;
                break;
            }

            case OpType::Relu: {
                Node *x = n->inputs[0];
                if (!has_shape(x)) {
                    if (err)
                        *err = n->name + ": Relu input missing shape";
                    return false;
                }
                n->meta.shape = x->meta.shape;
                break;
            }

            case OpType::FusedMatMulAddBias: {
                Node *a = n->inputs[0];
                Node *b = n->inputs[1];
                Node *bias = n->inputs[2];
                if (!has_shape(a) || !has_shape(b) || !has_shape(bias)) {
                    if (err)
                        *err = n->name + ": fused input missing shape";
                    return false;
                }
                if (a->meta.shape.size() != 2 || b->meta.shape.size() != 2 || bias->meta.shape.size() != 1) {
                    if (err)
                        *err = n->name + ": fused op requires [M,K],[K,N],[N]";
                    return false;
                }

                int M = a->meta.shape[0];
                int K1 = a->meta.shape[1];
                int K2 = b->meta.shape[0];
                int N = b->meta.shape[1];

                if (K1 != K2 || bias->meta.shape[0] != N) {
                    if (err)
                        *err = n->name + ": fused op shape mismatch";
                    return false;
                }

                n->meta.shape = {M, N};
                break;
            }

            case OpType::FusedMatMulAddBiasRelu: {
                Node *a = n->inputs[0];
                Node *b = n->inputs[1];
                Node *bias = n->inputs[2];
                if (!has_shape(a) || !has_shape(b) || !has_shape(bias)) {
                    if (err)
                        *err = n->name + ": fused input missing shape";
                    return false;
                }
                if (a->meta.shape.size() != 2 || b->meta.shape.size() != 2 || bias->meta.shape.size() != 1) {
                    if (err)
                        *err = n->name + ": fused op requires [M,K],[K,N],[N]";
                    return false;
                }

                int M = a->meta.shape[0];
                int K1 = a->meta.shape[1];
                int K2 = b->meta.shape[0];
                int N = b->meta.shape[1];

                if (K1 != K2 || bias->meta.shape[0] != N) {
                    if (err)
                        *err = n->name + ": fused op shape mismatch";
                    return false;
                }

                n->meta.shape = {M, N};
                break;
            }
        }
    }

    return true;
}

} // namespace mg