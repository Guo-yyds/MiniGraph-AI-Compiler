#pragma once
#include "mg/ir.h"
#include <string>

namespace mg {

// 生成一个单文件 C++ kernel（用于展示，不一定要编译链接）
std::string codegen_cpp(const Graph &g);

} // namespace mg