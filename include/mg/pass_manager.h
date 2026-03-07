#pragma once
#include "mg/ir.h"
#include "mg/passes.h"
#include <memory>
#include <vector>

namespace mg {

class Pass {
  public:
    virtual ~Pass() = default;
    virtual const char *name() const = 0;
    virtual PassResult run(Graph &g) = 0;
};

class PassManager {
  public:
    void add(std::unique_ptr<Pass> pass);
    PassResult run(Graph &g, bool iterate_to_fixpoint = false);

  private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

// wrappers for existing function-style passes
class FuseMatMulAddBiasPass : public Pass {
  public:
    const char *name() const override { return "FuseMatMulAddBias"; }
    PassResult run(Graph &g) override;
};

class FuseMatMulAddBiasReluPass : public Pass {
  public:
    const char *name() const override { return "FuseMatMulAddBiasRelu"; }
    PassResult run(Graph &g) override;
};

class DCEPass : public Pass {
  public:
    const char *name() const override { return "DCE"; }
    PassResult run(Graph &g) override;
};

} // namespace mg