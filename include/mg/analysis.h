#pragma once
#include "mg/ir.h"
#include <string>

namespace mg {

struct VerifyResult {
    bool ok = true;
    std::string message;
};

VerifyResult verify_graph(const Graph &g);
bool infer_shapes(Graph &g, std::string *err = nullptr);

} // namespace mg