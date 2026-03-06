#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <sstream>
#include <iostream>

namespace mg {

inline std::string join(const std::vector<int> &v, const char *sep = ",")
{
    std::ostringstream oss;
    for (size_t i = 0; i < v.size(); i++) {
        if (i)
            oss << sep;
        oss << v[i];
    }
    return oss.str();
}

inline void check(bool ok, const std::string &msg)
{
    if (!ok)
        throw std::runtime_error(msg);
}

} // namespace mg