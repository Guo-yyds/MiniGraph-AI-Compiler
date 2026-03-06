#include "mg/ir.h"
#include "mg/passes.h"
#include "mg/runtime.h"
#include "mg/codegen.h"
#include "mg/utils.h"

#include <iostream>
#include <random>
#include <chrono>
#include <fstream>

using namespace mg;

static Tensor rand_tensor(const std::vector<int> &shape, float lo = -1.f, float hi = 1.f)
{
    Tensor t;
    t.meta.shape = shape;
    t.data.resize(Tensor::numel(shape));
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto &x : t.data)
        x = dist(rng);
    return t;
}

static double now_ms()
{
    using clk = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    std::string path = (argc > 1) ? argv[1] : "graphs/demo.json";
    Graph g = load_graph_json(path);

    std::cout << "Loaded graph: " << g.name << "\n";
    std::cout << "Nodes: " << g.nodes.size() << "\n";

    // Pass pipeline: fuse then DCE
    auto f = run_fuse_matmul_addbias(g);
    auto d = run_dce(g);

    std::cout << "[Pass] fuse: changed=" << f.changed << " fused=" << f.fused << "\n";
    std::cout << "[Pass] dce : changed=" << d.changed << " removed=" << d.removed << "\n";
    std::cout << "After passes, nodes: " << g.nodes.size() << "\n";

    // Prepare inputs
    // assume demo shapes exist on nodes
    int M = g.get("A")->meta.shape[0];
    int K = g.get("A")->meta.shape[1];
    int N = g.get("B")->meta.shape[1];

    Tensor A = rand_tensor({M, K});
    Tensor B = rand_tensor({K, N});
    Tensor bias = rand_tensor({N});

    Executor exe(g);
    exe.set_input("A", A);
    exe.set_input("B", B);
    exe.set_input("bias", bias);

    // Warmup + timing
    int iters = 20;
    for (int i = 0; i < 3; i++)
        exe.run();

    double t0 = now_ms();
    for (int i = 0; i < iters; i++) {
        auto outs = exe.run();
        (void)outs;
    }
    double t1 = now_ms();
    std::cout << "Avg runtime: " << (t1 - t0) / iters << " ms\n";

    // Codegen output
    std::string cpp = codegen_cpp(g);
    std::ofstream ofs("generated_kernel.cpp");
    ofs << cpp;
    std::cout << "Wrote generated C++ to generated_kernel.cpp\n";
    return 0;
}