#pragma once
#include "mg/ir.h"

namespace mg {

struct PassResult {
    bool changed{false};
    int removed{0};
    int fused{0};
};

PassResult run_dce(Graph &g);
PassResult run_fuse_matmul_addbias(Graph &g);
PassResult run_fuse_matmul_addbias_relu(Graph &g);

} // namespace mg