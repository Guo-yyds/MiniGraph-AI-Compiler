#include "mg/pass_manager.h"
#include <iostream>

namespace mg {

void PassManager::add(std::unique_ptr<Pass> pass) { passes_.push_back(std::move(pass)); }

PassResult PassManager::run(Graph &g, bool iterate_to_fixpoint)
{
    PassResult final_result{};
    bool any_changed = false;

    if (!iterate_to_fixpoint) {
        for (auto &pass : passes_) {
            PassResult r = pass->run(g);
            std::cout << "[Pass] " << pass->name() << " changed=" << (r.changed ? 1 : 0) << "\n";
            any_changed = any_changed || r.changed;
        }
        final_result.changed = any_changed;
        return final_result;
    }

    bool changed_this_round = false;
    do {
        changed_this_round = false;
        for (auto &pass : passes_) {
            PassResult r = pass->run(g);
            std::cout << "[Pass] " << pass->name() << " changed=" << (r.changed ? 1 : 0) << "\n";
            changed_this_round = changed_this_round || r.changed;
            any_changed = any_changed || r.changed;
        }
    } while (changed_this_round);

    final_result.changed = any_changed;
    return final_result;
}

PassResult FuseMatMulAddBiasPass::run(Graph &g) { return run_fuse_matmul_addbias(g); }

PassResult FuseMatMulAddBiasReluPass::run(Graph &g) { return run_fuse_matmul_addbias_relu(g); }

PassResult DCEPass::run(Graph &g) { return run_dce(g); }

} // namespace mg