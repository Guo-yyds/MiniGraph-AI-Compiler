#include "mg/ir.h"
#include "mg/analysis.h"
#include "mg/passes.h"
#include "mg/pass_manager.h"
#include "mg/runtime.h"
#include "mg/codegen.h"
#include "mg/utils.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mg;

static Tensor rand_tensor(const std::vector<int>& shape, float lo = -1.f, float hi = 1.f) {
    Tensor t;
    t.meta.shape = shape;
    t.data.resize(Tensor::numel(shape));

    static std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : t.data) x = dist(rng);
    return t;
}

static double now_ms() {
    using clk = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path);
    check(ofs.good(), "failed to open file for write: " + path);
    ofs << content;
    check(ofs.good(), "failed to write file: " + path);
}

static void compile_generated_kernel(const std::string& cpp_path, const std::string& so_path) {
    std::string cmd =
        "g++ -std=c++17 -O2 -shared -fPIC " + cpp_path + " -o " + so_path;
    int ret = std::system(cmd.c_str());
    check(ret == 0, "failed to compile generated kernel: " + cpp_path);
}

using GeneratedRunFn = void(*)(const float**, float**);

static GeneratedRunFn load_generated_run(const std::string& so_path, void** handle_out) {
    dlerror(); // clear old error state first

    void* handle = dlopen(so_path.c_str(), RTLD_NOW);
    if (handle == nullptr) {
        const char* err = dlerror();
        throw std::runtime_error(
            std::string("dlopen failed: ") + (err ? err : "unknown error"));
    }

    dlerror(); // clear before dlsym
    void* sym = dlsym(handle, "run");
    const char* err = dlerror();
    if (err != nullptr) {
        dlclose(handle);
        throw std::runtime_error(std::string("dlsym failed: ") + err);
    }

    *handle_out = handle;
    return reinterpret_cast<GeneratedRunFn>(sym);
}

static std::vector<const float*> make_codegen_input_ptrs(
    const Graph& g,
    const std::unordered_map<std::string, Tensor>& inputs) {
    std::vector<const float*> ptrs;
    ptrs.reserve(g.inputs.size());
    for (Node* in : g.inputs) {
        auto it = inputs.find(in->name);
        check(it != inputs.end(), "missing input tensor: " + in->name);
        ptrs.push_back(it->second.data.data());
    }
    return ptrs;
}

static std::vector<std::vector<float>> make_codegen_output_buffers(const Graph& g) {
    std::vector<std::vector<float>> bufs;
    bufs.reserve(g.outputs.size());
    for (Node* out : g.outputs) {
        check(out != nullptr, "null graph output");
        check(!out->meta.shape.empty(), "graph output missing shape: " + out->name);
        bufs.emplace_back((size_t)Tensor::numel(out->meta.shape), 0.0f);
    }
    return bufs;
}

static std::vector<float*> make_codegen_output_ptrs(std::vector<std::vector<float>>& bufs) {
    std::vector<float*> ptrs;
    ptrs.reserve(bufs.size());
    for (auto& b : bufs) {
        ptrs.push_back(b.data());
    }
    return ptrs;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "output size mismatch");
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void print_tensor_brief(const std::string& name, const Tensor& t, int limit = 8) {
    std::cout << name << " shape=[" << join(t.meta.shape) << "] data=[";
    for (int i = 0; i < (int)t.data.size() && i < limit; ++i) {
        if (i) std::cout << ", ";
        std::cout << t.data[i];
    }
    if ((int)t.data.size() > limit) std::cout << ", ...";
    std::cout << "]\n";
}

static std::unordered_map<std::string, Tensor> make_random_inputs(const Graph& g) {
    std::unordered_map<std::string, Tensor> inputs;
    for (Node* in : g.inputs) {
        check(in != nullptr, "graph has null input");
        check(!in->name.empty(), "input node has empty name");
        check(!in->meta.shape.empty(), "input node missing shape: " + in->name);
        inputs.emplace(in->name, rand_tensor(in->meta.shape));
    }
    return inputs;
}

static void set_executor_inputs(Executor& exe, const std::unordered_map<std::string, Tensor>& inputs) {
    for (const auto& kv : inputs) {
        exe.set_input(kv.first, kv.second);
    }
}

int main(int argc, char** argv) {
    try {
        std::string path = (argc > 1) ? argv[1] : "graphs/demo.json";

        Graph g = load_graph_json(path);
        std::cout << "Loaded graph: " << g.name << "\n";
        std::cout << "Nodes before passes: " << g.nodes.size() << "\n";
        std::cout << "Graph inputs: ";
        for (size_t i = 0; i < g.inputs.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << g.inputs[i]->name;
        }
        std::cout << "\n";
        std::cout << "Graph outputs: ";
        for (size_t i = 0; i < g.outputs.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << g.outputs[i]->name;
        }
        std::cout << "\n";

        auto vr = mg::verify_graph(g);
        if (!vr.ok) {
            std::cerr << "[verify_graph] " << vr.message << std::endl;
            return 1;
        }

        std::string err;
        if (!mg::infer_shapes(g, &err)) {
            std::cerr << "[infer_shapes] " << err << std::endl;
            return 1;
        }

        // Pass pipeline
        mg::PassManager pm;
        pm.add(std::make_unique<mg::FuseMatMulAddBiasPass>());
        pm.add(std::make_unique<mg::FuseMatMulAddBiasReluPass>());
        pm.add(std::make_unique<mg::DCEPass>());
        pm.run(g, false);

        std::cout << "Nodes after passes: " << g.nodes.size() << "\n";

        // 自动按 graph.inputs 生成随机输入
        auto inputs = make_random_inputs(g);
        for (const auto& kv : inputs) {
            print_tensor_brief("[Input] " + kv.first, kv.second, 4);
        }

        // Runtime reference
        Executor exe(g);
        set_executor_inputs(exe, inputs);

        for (int i = 0; i < 3; ++i) {
            auto outs = exe.run();
            (void)outs;
        }

        int iters = 20;
        double t0 = now_ms();
        std::vector<Tensor> ref_outs;
        for (int i = 0; i < iters; ++i) {
            ref_outs = exe.run();
        }
        double t1 = now_ms();

        check(!ref_outs.empty(), "runtime returned no outputs");
        std::cout << "Avg runtime: " << (t1 - t0) / iters << " ms\n";

        for (size_t i = 0; i < ref_outs.size(); ++i) {
            print_tensor_brief("[Runtime Output " + std::to_string(i) + "]", ref_outs[i]);
        }

        // 只有单输出图才做当前这版 codegen compare
        if (g.outputs.size() != 1) {
            std::cout << "[Codegen Check] skipped: current codegen compare only supports single-output graph\n";
            return 0;
        }

        // Codegen
        std::string cpp = codegen_cpp(g);
        std::string cpp_path = "generated_kernel.cpp";
        std::string so_path = "./libgenerated_kernel.so";

        write_text_file(cpp_path, cpp);
        std::cout << "Wrote generated C++ to " << cpp_path << "\n";

        compile_generated_kernel(cpp_path, so_path);
        std::cout << "Compiled generated kernel to " << so_path << "\n";

        // Load and run generated kernel
        void* so_handle = nullptr;
        GeneratedRunFn fn = load_generated_run(so_path, &so_handle);

        const Tensor& ref = ref_outs[0];
        auto input_ptrs = make_codegen_input_ptrs(g, inputs);
        auto output_bufs = make_codegen_output_buffers(g);
        auto output_ptrs = make_codegen_output_ptrs(output_bufs);

        fn(input_ptrs.data(), output_ptrs.data());

        check(ref_outs.size() == output_bufs.size(), "runtime/codegen output count mismatch");

        float maxv = 0.0f;
        for (size_t i = 0; i < ref_outs.size(); ++i) {
            float e = max_abs_diff(ref_outs[i].data, output_bufs[i]);
            if (e > maxv)
                maxv = e;
            std::cout << "[Codegen Check] output[" << i << "] max_abs_diff = " << e << "\n";
        }
        std::cout << "[Codegen Check] global max_abs_diff = " << maxv << "\n";

        if (so_handle) {
            dlclose(so_handle);
        }

        return (maxv <= 1e-5f) ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}