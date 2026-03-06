cmake_minimum_required(VERSION 3.16)
project(minigraph_compiler CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(minigraph
  src/main.cpp
  src/ir.cpp
  src/passes.cpp
  src/runtime.cpp
  src/codegen.cpp
)

target_include_directories(minigraph PRIVATE
  include
  .
)

# nlohmann json single header:
# put it at third_party/nlohmann/json.hpp