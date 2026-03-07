#include "mg/codegen.h"
#include "mg/utils.h"

#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mg {

static std::string vec_name(const Node *n, std::unordered_map<const Node *, std::string> &names, int &temp_id)
{
    auto it = names.find(n);
    if (it != names.end())
        return it->second;

    std::string v = "t" + std::to_string(temp_id++);
    names.emplace(n, v);
    return v;
}

static int64_t numel(const std::vector<int> &shape)
{
    int64_t r = 1;
    for (int d : shape) {
        check(d >= 0, "negative dim in shape");
        r *= static_cast<int64_t>(d);
    }
    return r;
}

static void emit_matmul(std::ostringstream &o, const Node *n, std::unordered_map<const Node *, std::string> &names,
                        int &temp_id)
{
    check(n->inputs.size() == 2, "MatMul expects 2 inputs: " + n->name);

    const Node *a = n->inputs[0];
    const Node *b = n->inputs[1];
    check(a && b, "MatMul has null input: " + n->name);
    check(a->meta.shape.size() == 2, "MatMul lhs must be 2D: " + a->name);
    check(b->meta.shape.size() == 2, "MatMul rhs must be 2D: " + b->name);

    const int M = a->meta.shape[0];
    const int K = a->meta.shape[1];
    const int K2 = b->meta.shape[0];
    const int N = b->meta.shape[1];
    check(K == K2, "MatMul shape mismatch in codegen: " + n->name);

    const std::string va = vec_name(a, names, temp_id);
    const std::string vb = vec_name(b, names, temp_id);
    const std::string vo = vec_name(n, names, temp_id);

    o << "  std::vector<float> " << vo << "((size_t)" << M << " * (size_t)" << N << ", 0.0f);\n";
    o << "  for (int i = 0; i < " << M << "; ++i) {\n";
    o << "    for (int j = 0; j < " << N << "; ++j) {\n";
    o << "      float acc = 0.0f;\n";
    o << "      for (int k = 0; k < " << K << "; ++k) {\n";
    o << "        acc += " << va << "[(size_t)i * " << K << " + k] * " << vb << "[(size_t)k * " << N << " + j];\n";
    o << "      }\n";
    o << "      " << vo << "[(size_t)i * " << N << " + j] = acc;\n";
    o << "    }\n";
    o << "  }\n\n";
}

static void emit_addbias(std::ostringstream &o, const Node *n, std::unordered_map<const Node *, std::string> &names,
                         int &temp_id)
{
    check(n->inputs.size() == 2, "AddBias expects 2 inputs: " + n->name);

    const Node *x = n->inputs[0];
    const Node *bias = n->inputs[1];
    check(x && bias, "AddBias has null input: " + n->name);
    check(x->meta.shape.size() == 2, "AddBias data must be 2D: " + x->name);
    check(bias->meta.shape.size() == 1, "AddBias bias must be 1D: " + bias->name);

    const int M = x->meta.shape[0];
    const int N = x->meta.shape[1];
    check(bias->meta.shape[0] == N, "AddBias shape mismatch in codegen: " + n->name);

    const std::string vx = vec_name(x, names, temp_id);
    const std::string vb = vec_name(bias, names, temp_id);
    const std::string vo = vec_name(n, names, temp_id);

    o << "  std::vector<float> " << vo << "((size_t)" << M << " * (size_t)" << N << ");\n";
    o << "  for (int i = 0; i < " << M << "; ++i) {\n";
    o << "    for (int j = 0; j < " << N << "; ++j) {\n";
    o << "      " << vo << "[(size_t)i * " << N << " + j] = " << vx << "[(size_t)i * " << N << " + j] + " << vb
      << "[j];\n";
    o << "    }\n";
    o << "  }\n\n";
}

static void emit_relu(std::ostringstream &o, const Node *n, std::unordered_map<const Node *, std::string> &names,
                      int &temp_id)
{
    check(n->inputs.size() == 1, "Relu expects 1 input: " + n->name);

    const Node *x = n->inputs[0];
    check(x != nullptr, "Relu has null input: " + n->name);
    check(!x->meta.shape.empty(), "Relu input missing shape: " + x->name);

    const int64_t N = numel(x->meta.shape);
    const std::string vx = vec_name(x, names, temp_id);
    const std::string vo = vec_name(n, names, temp_id);

    o << "  std::vector<float> " << vo << "((size_t)" << N << ");\n";
    o << "  for (size_t i = 0; i < (size_t)" << N << "; ++i) {\n";
    o << "    float v = " << vx << "[i];\n";
    o << "    " << vo << "[i] = v > 0.0f ? v : 0.0f;\n";
    o << "  }\n\n";
}

static void emit_fused_matmul_addbias(std::ostringstream &o, const Node *n,
                                      std::unordered_map<const Node *, std::string> &names, int &temp_id)
{
    check(n->inputs.size() == 3, "FusedMatMulAddBias expects 3 inputs: " + n->name);

    const Node *a = n->inputs[0];
    const Node *b = n->inputs[1];
    const Node *bias = n->inputs[2];
    check(a && b && bias, "FusedMatMulAddBias has null input: " + n->name);
    check(a->meta.shape.size() == 2, "FusedMatMulAddBias lhs must be 2D: " + a->name);
    check(b->meta.shape.size() == 2, "FusedMatMulAddBias rhs must be 2D: " + b->name);
    check(bias->meta.shape.size() == 1, "FusedMatMulAddBias bias must be 1D: " + bias->name);

    const int M = a->meta.shape[0];
    const int K = a->meta.shape[1];
    const int K2 = b->meta.shape[0];
    const int N = b->meta.shape[1];
    check(K == K2, "FusedMatMulAddBias K mismatch in codegen: " + n->name);
    check(bias->meta.shape[0] == N, "FusedMatMulAddBias bias mismatch in codegen: " + n->name);

    const std::string va = vec_name(a, names, temp_id);
    const std::string vb = vec_name(b, names, temp_id);
    const std::string vbi = vec_name(bias, names, temp_id);
    const std::string vo = vec_name(n, names, temp_id);

    o << "  std::vector<float> " << vo << "((size_t)" << M << " * (size_t)" << N << ");\n";
    o << "  for (int i = 0; i < " << M << "; ++i) {\n";
    o << "    for (int j = 0; j < " << N << "; ++j) {\n";
    o << "      float acc = 0.0f;\n";
    o << "      for (int k = 0; k < " << K << "; ++k) {\n";
    o << "        acc += " << va << "[(size_t)i * " << K << " + k] * " << vb << "[(size_t)k * " << N << " + j];\n";
    o << "      }\n";
    o << "      " << vo << "[(size_t)i * " << N << " + j] = acc + " << vbi << "[j];\n";
    o << "    }\n";
    o << "  }\n\n";
}

static void emit_fused_matmul_addbias_relu(std::ostringstream &o, const Node *n,
                                           std::unordered_map<const Node *, std::string> &names, int &temp_id)
{
    check(n->inputs.size() == 3, "FusedMatMulAddBiasRelu expects 3 inputs: " + n->name);

    const Node *a = n->inputs[0];
    const Node *b = n->inputs[1];
    const Node *bias = n->inputs[2];
    check(a && b && bias, "FusedMatMulAddBiasRelu has null input: " + n->name);
    check(a->meta.shape.size() == 2, "FusedMatMulAddBiasRelu lhs must be 2D: " + a->name);
    check(b->meta.shape.size() == 2, "FusedMatMulAddBiasRelu rhs must be 2D: " + b->name);
    check(bias->meta.shape.size() == 1, "FusedMatMulAddBiasRelu bias must be 1D: " + bias->name);

    const int M = a->meta.shape[0];
    const int K = a->meta.shape[1];
    const int K2 = b->meta.shape[0];
    const int N = b->meta.shape[1];
    check(K == K2, "FusedMatMulAddBiasRelu K mismatch in codegen: " + n->name);
    check(bias->meta.shape[0] == N, "FusedMatMulAddBiasRelu bias mismatch in codegen: " + n->name);

    const std::string va = vec_name(a, names, temp_id);
    const std::string vb = vec_name(b, names, temp_id);
    const std::string vbi = vec_name(bias, names, temp_id);
    const std::string vo = vec_name(n, names, temp_id);

    o << "  std::vector<float> " << vo << "((size_t)" << M << " * (size_t)" << N << ");\n";
    o << "  for (int i = 0; i < " << M << "; ++i) {\n";
    o << "    for (int j = 0; j < " << N << "; ++j) {\n";
    o << "      float acc = 0.0f;\n";
    o << "      for (int k = 0; k < " << K << "; ++k) {\n";
    o << "        acc += " << va << "[(size_t)i * " << K << " + k] * " << vb << "[(size_t)k * " << N << " + j];\n";
    o << "      }\n";
    o << "      acc += " << vbi << "[j];\n";
    o << "      " << vo << "[(size_t)i * " << N << " + j] = acc > 0.0f ? acc : 0.0f;\n";
    o << "    }\n";
    o << "  }\n\n";
}

std::string codegen_cpp(const Graph &g)
{
    check(!g.outputs.empty(), "codegen requires at least one graph output");

    auto order = g.topo_sort();

    std::ostringstream o;
    o << "// generated by MiniGraph AI Compiler\n";
    o << "#include <algorithm>\n";
    o << "#include <cstddef>\n";
    o << "#include <vector>\n\n";

    // 通用 ABI:
    //   inputs[i]  <-> g.inputs[i]
    //   outputs[i] <-> g.outputs[i]
    o << "extern \"C\" void run(const float** inputs, float** outputs) {\n";
    o << "  // graph: " << g.name << "\n\n";

    std::unordered_map<const Node *, std::string> names;
    int temp_id = 0;

    // Input 节点映射到 inputs[i]
    for (size_t i = 0; i < g.inputs.size(); ++i) {
        Node *in = g.inputs[i];
        check(in != nullptr, "null graph input");
        names[in] = "inputs[" + std::to_string(i) + "]";
    }

    for (Node *n : order) {
        check(n != nullptr, "null node in topo order");
        if (n->is_dead)
            continue;

        switch (n->op) {
            case OpType::Input:
                break;

            case OpType::Const:
                check(false, "codegen does not support Const yet: " + n->name);
                break;

            case OpType::MatMul:
                emit_matmul(o, n, names, temp_id);
                break;

            case OpType::AddBias:
                emit_addbias(o, n, names, temp_id);
                break;

            case OpType::Relu:
                emit_relu(o, n, names, temp_id);
                break;

            case OpType::FusedMatMulAddBias:
                emit_fused_matmul_addbias(o, n, names, temp_id);
                break;

            case OpType::FusedMatMulAddBiasRelu:
                emit_fused_matmul_addbias_relu(o, n, names, temp_id);
                break;
        }
    }

    // 按 outputs[i] 写回
    for (size_t oi = 0; oi < g.outputs.size(); ++oi) {
        Node *out_node = g.outputs[oi];
        check(out_node != nullptr, "null graph output");
        check(!out_node->meta.shape.empty(), "graph output missing shape: " + out_node->name);

        const std::string final_v = vec_name(out_node, names, temp_id);
        const int64_t final_numel = numel(out_node->meta.shape);

        o << "  for (size_t i = 0; i < (size_t)" << final_numel << "; ++i) {\n";
        o << "    outputs[" << oi << "][i] = " << final_v << "[i];\n";
        o << "  }\n";
    }

    o << "}\n";

    return o.str();
}

} // namespace mg