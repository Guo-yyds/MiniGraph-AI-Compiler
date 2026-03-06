import json
import argparse

# 一个极简的图描述：nodes + edges(用 inputs 表示)
# node: { "name":, "op":, "inputs":[], "attrs":{}, "shape":[...], "dtype":"f32" }

def build_demo_graph(M=64, N=64, K=64):
    # A(M,K) B(K,N) C(M,N) bias(N)
    # out = relu(matmul(A,B) + bias)
    nodes = []

    def add_node(name, op, inputs=None, attrs=None, shape=None, dtype="f32"):
        nodes.append({
            "name": name,
            "op": op,
            "inputs": inputs or [],
            "attrs": attrs or {},
            "shape": shape or [],
            "dtype": dtype
        })

    add_node("A", "Input", shape=[M, K])
    add_node("B", "Input", shape=[K, N])
    add_node("bias", "Input", shape=[N])

    add_node("mm", "MatMul", inputs=["A", "B"], shape=[M, N])
    add_node("add", "AddBias", inputs=["mm", "bias"], shape=[M, N])
    add_node("out", "Relu", inputs=["add"], shape=[M, N])

    graph = {
        "name": "demo_matmul_add_relu",
        "inputs": ["A", "B", "bias"],
        "outputs": ["out"],
        "nodes": nodes
    }
    return graph

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="graphs/demo.json")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--K", type=int, default=64)
    args = ap.parse_args()

    g = build_demo_graph(args.M, args.N, args.K)
    with open(args.out, "w") as f:
        json.dump(g, f, indent=2)
    print(f"wrote graph to {args.out}")

if __name__ == "__main__":
    main()