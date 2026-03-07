#include "mg/passes.h"
#include "mg/utils.h"
#include <unordered_set>
#include <queue>
#include <algorithm>

namespace mg {

static void mark_live_from(Node *n, std::unordered_set<Node *> &live)
{
    std::queue<Node *> q;
    q.push(n);
    while (!q.empty()) {
        Node *u = q.front();
        q.pop();
        if (live.insert(u).second) {
            for (Node *in : u->inputs)
                q.push(in);
        }
    }
}

PassResult run_dce(Graph &g)
{
    PassResult r;
    std::unordered_set<Node *> live;

    for (Node *out : g.outputs)
        mark_live_from(out, live);

    // 标记 dead
    for (auto &up : g.nodes) {
        Node *n = up.get();
        bool is_live = live.count(n) != 0;
        n->is_dead = !is_live;
    }

    // 物理删除 dead 节点（保持实现简单：重建 nodes/name2node）
    std::vector<std::unique_ptr<Node>> new_nodes;
    new_nodes.reserve(g.nodes.size());
    g.name2node.clear();

    for (auto &up : g.nodes) {
        if (up->is_dead) {
            r.removed++;
            r.changed = true;
            continue;
        }
        Node *raw = up.get();
        g.name2node.emplace(raw->name, raw);
        new_nodes.emplace_back(std::move(up));
    }
    g.nodes = std::move(new_nodes);

    // 清理 inputs 里指向 dead 的（理论上 live 的不会指向 dead，但保险）
    for (auto &up : g.nodes) {
        auto &ins = up->inputs;
        ins.erase(std::remove_if(ins.begin(), ins.end(), [](Node *p) { return p == nullptr || p->is_dead; }),
                  ins.end());
        up->is_dead = false;
    }

    g.build_use_lists();
    return r;
}

PassResult run_fuse_matmul_addbias(Graph &g)
{
    PassResult r;

    // pattern: AddBias(MatMul(A,B), bias)
    // 替换为 FusedMatMulAddBias(A,B,bias)
    for (auto &up : g.nodes) {
        Node *add = up.get();
        if (add->op != OpType::AddBias)
            continue;
        if (add->inputs.size() != 2)
            continue;

        Node *mm = add->inputs[0];
        Node *bias = add->inputs[1];

        if (!mm || mm->op != OpType::MatMul)
            continue;
        if (mm->inputs.size() != 2)
            continue;

        // 如果 MatMul 被多个 user 用，不融合（避免复制）
        if (mm->users.size() != 1)
            continue;

        // fuse
        add->op = OpType::FusedMatMulAddBias;
        add->inputs = {mm->inputs[0], mm->inputs[1], bias};
        r.fused++;
        r.changed = true;

        // mm 变成 dead（后续 DCE 删除）
        mm->is_dead = true;
    }

    g.build_use_lists();
    return r;
}

PassResult run_fuse_matmul_addbias_relu(Graph &g)
{
    PassResult r;

    // pattern: Relu(AddBias(MatMul(A,B), bias))
    // 替换为 FusedMatMulAddBiasRelu(A,B,bias)
    for (auto &up : g.nodes) {
        Node *relu = up.get();
        if (relu->op != OpType::Relu)
            continue;
        if (relu->inputs.size() != 1)
            continue;

        Node *fused = relu->inputs[0];
        if (!fused || fused->op != OpType::FusedMatMulAddBias)
            continue;
        if (fused->inputs.size() != 3)
            continue;

        if (fused->users.size() != 1)
            continue;

        Node *a = fused->inputs[0];
        Node *b = fused->inputs[1];
        Node *bias = fused->inputs[2];

        relu->op = OpType::FusedMatMulAddBiasRelu;
        relu->inputs = {a, b, bias};
        r.fused++;
        r.changed = true;

        fused->is_dead = true;
    }
    g.build_use_lists();
    return r;
}

} // namespace mg