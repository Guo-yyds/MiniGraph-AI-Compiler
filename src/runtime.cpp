#include "mg/runtime.h"
#include "mg/utils.h"
#include <algorithm>
#include <cmath>

namespace mg {

size_t Tensor::numel(const std::vector<int> &shape)
{
    size_t n = 1;
    for (int d : shape)
        n *= (size_t)d;
    return n;
}

void Tensor::resize_like(const TensorMeta &m)
{
    meta = m;
    data.resize(numel(meta.shape));
}

Executor::Executor(Graph &g) : g_(g) { order_ = g_.topo_sort(); }

void Executor::set_input(const std::string &name, const Tensor &t) { ctx_.tensors[name] = t; }

static void matmul_f32(const Tensor &A, const Tensor &B, Tensor &C)
{
    // A(M,K) B(K,N) -> C(M,N)
    auto M = A.meta.shape[0];
    auto K = A.meta.shape[1];
    auto K2 = B.meta.shape[0];
    auto N = B.meta.shape[1];
    check(K == K2, "matmul shape mismatch");

    C.meta.shape = {M, N};
    C.data.assign((size_t)M * (size_t)N, 0.0f);

    const float *a = A.ptr();
    const float *b = B.ptr();
    float *c = C.ptr();

    // naive
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float aik = a[(size_t)i * K + k];
            for (int j = 0; j < N; j++) {
                c[(size_t)i * N + j] += aik * b[(size_t)k * N + j];
            }
        }
    }
}

static void addbias_f32(const Tensor &X, const Tensor &bias, Tensor &Y)
{
    // X(M,N) + bias(N)
    auto M = X.meta.shape[0];
    auto N = X.meta.shape[1];
    check((int)bias.meta.shape.size() == 1 && bias.meta.shape[0] == N, "bias shape mismatch");
    Y.meta.shape = {M, N};
    Y.data.resize((size_t)M * (size_t)N);

    const float *x = X.ptr();
    const float *b = bias.ptr();
    float *y = Y.ptr();

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            y[(size_t)i * N + j] = x[(size_t)i * N + j] + b[j];
        }
    }
}

static void relu_f32(const Tensor &X, Tensor &Y)
{
    Y.meta.shape = X.meta.shape;
    Y.data.resize(X.data.size());
    for (size_t i = 0; i < X.data.size(); i++) {
        Y.data[i] = std::max(0.0f, X.data[i]);
    }
}

static void fused_mm_addbias_f32(const Tensor &A, const Tensor &B, const Tensor &bias, Tensor &Y)
{
    // Y = matmul(A,B) + bias
    Tensor tmp;
    matmul_f32(A, B, tmp);
    addbias_f32(tmp, bias, Y);
}

static void fused_matmul_addbias_relu_f32(const Tensor &A, const Tensor &B, const Tensor &bias, Tensor &Y)
{
    // Y = relu(matmul(A,B) + bias)
    Tensor tmp;
    fused_mm_addbias_f32(A, B, bias, tmp);
    relu_f32(tmp, Y);
}

void Executor::eval_node(Node *n)
{
    auto &T = ctx_.tensors;

    if (n->op == OpType::Input) {
        check(T.count(n->name), "missing input tensor: " + n->name);
        return;
    }

    if (n->op == OpType::MatMul) {
        check(n->inputs.size() == 2, "MatMul inputs !=2");
        Tensor out;
        matmul_f32(T[n->inputs[0]->name], T[n->inputs[1]->name], out);
        T[n->name] = std::move(out);
        return;
    }

    if (n->op == OpType::AddBias) {
        check(n->inputs.size() == 2, "AddBias inputs !=2");
        Tensor out;
        addbias_f32(T[n->inputs[0]->name], T[n->inputs[1]->name], out);
        T[n->name] = std::move(out);
        return;
    }

    if (n->op == OpType::Relu) {
        check(n->inputs.size() == 1, "Relu inputs !=1");
        Tensor out;
        relu_f32(T[n->inputs[0]->name], out);
        T[n->name] = std::move(out);
        return;
    }

    if (n->op == OpType::FusedMatMulAddBias) {
        check(n->inputs.size() == 3, "FusedMatMulAddBias inputs !=3");
        Tensor out;
        fused_mm_addbias_f32(T[n->inputs[0]->name], T[n->inputs[1]->name], T[n->inputs[2]->name], out);
        T[n->name] = std::move(out);
        return;
    }

    if (n->op == OpType::FusedMatMulAddBiasRelu) {
        check(n->inputs.size() == 3, "FusedMatMulAddBiasRelu inputs !=3");
        Tensor out;
        fused_matmul_addbias_relu_f32(T[n->inputs[0]->name], T[n->inputs[1]->name], T[n->inputs[2]->name], out);
        T[n->name] = std::move(out);
        return;
    }

    throw std::runtime_error("unhandled op: " + op_to_string(n->op));
}

std::vector<Tensor> Executor::run()
{
    for (Node *n : order_) {
        eval_node(n);
    }
    std::vector<Tensor> outs;
    for (Node *o : g_.outputs) {
        outs.push_back(ctx_.tensors.at(o->name));
    }
    return outs;
}

} // namespace mg