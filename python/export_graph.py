import argparse
import json
import os
from typing import Dict, List, Optional


def add_node(nodes: List[Dict], name: str, op: str,
             inputs: Optional[List[str]] = None,
             attrs: Optional[Dict] = None,
             shape: Optional[List[int]] = None,
             dtype: str = "f32") -> None:
    nodes.append({
        "name": name,
        "op": op,
        "inputs": inputs or [],
        "attrs": attrs or {},
        "shape": shape or [],
        "dtype": dtype,
    })


def build_linear(M: int, K: int, N: int) -> Dict:
    # out = matmul(A, B) + bias
    nodes: List[Dict] = []
    add_node(nodes, "A", "Input", shape=[M, K])
    add_node(nodes, "B", "Input", shape=[K, N])
    add_node(nodes, "bias", "Input", shape=[N])

    add_node(nodes, "mm", "MatMul", inputs=["A", "B"], shape=[M, N])
    add_node(nodes, "out", "AddBias", inputs=["mm", "bias"], shape=[M, N])

    return {
        "name": "linear",
        "inputs": ["A", "B", "bias"],
        "outputs": ["out"],
        "nodes": nodes,
    }


def build_linear_relu(M: int, K: int, N: int) -> Dict:
    # out = relu(matmul(A, B) + bias)
    nodes: List[Dict] = []
    add_node(nodes, "A", "Input", shape=[M, K])
    add_node(nodes, "B", "Input", shape=[K, N])
    add_node(nodes, "bias", "Input", shape=[N])

    add_node(nodes, "mm", "MatMul", inputs=["A", "B"], shape=[M, N])
    add_node(nodes, "add", "AddBias", inputs=["mm", "bias"], shape=[M, N])
    add_node(nodes, "out", "Relu", inputs=["add"], shape=[M, N])

    return {
        "name": "linear_relu",
        "inputs": ["A", "B", "bias"],
        "outputs": ["out"],
        "nodes": nodes,
    }


def build_mlp2(M: int, K: int, H: int, N: int) -> Dict:
    # out = relu(matmul(relu(matmul(A, W1)+b1), W2)+b2)
    nodes: List[Dict] = []
    add_node(nodes, "A", "Input", shape=[M, K])

    add_node(nodes, "W1", "Input", shape=[K, H])
    add_node(nodes, "b1", "Input", shape=[H])

    add_node(nodes, "W2", "Input", shape=[H, N])
    add_node(nodes, "b2", "Input", shape=[N])

    add_node(nodes, "mm1", "MatMul", inputs=["A", "W1"], shape=[M, H])
    add_node(nodes, "add1", "AddBias", inputs=["mm1", "b1"], shape=[M, H])
    add_node(nodes, "relu1", "Relu", inputs=["add1"], shape=[M, H])

    add_node(nodes, "mm2", "MatMul", inputs=["relu1", "W2"], shape=[M, N])
    add_node(nodes, "add2", "AddBias", inputs=["mm2", "b2"], shape=[M, N])
    add_node(nodes, "out", "Relu", inputs=["add2"], shape=[M, N])

    return {
        "name": "mlp2",
        "inputs": ["A", "W1", "b1", "W2", "b2"],
        "outputs": ["out"],
        "nodes": nodes,
    }


def build_two_branch(M: int, K: int, N: int) -> Dict:
    # 两条支路共享输入，适合测试 DCE / user 关系 / 更复杂图结构
    # out1 = relu(matmul(A, B1) + bias1)
    # out2 = relu(matmul(A, B2) + bias2)
    nodes: List[Dict] = []
    add_node(nodes, "A", "Input", shape=[M, K])

    add_node(nodes, "B1", "Input", shape=[K, N])
    add_node(nodes, "bias1", "Input", shape=[N])

    add_node(nodes, "B2", "Input", shape=[K, N])
    add_node(nodes, "bias2", "Input", shape=[N])

    add_node(nodes, "mm1", "MatMul", inputs=["A", "B1"], shape=[M, N])
    add_node(nodes, "add1", "AddBias", inputs=["mm1", "bias1"], shape=[M, N])
    add_node(nodes, "out1", "Relu", inputs=["add1"], shape=[M, N])

    add_node(nodes, "mm2", "MatMul", inputs=["A", "B2"], shape=[M, N])
    add_node(nodes, "add2", "AddBias", inputs=["mm2", "bias2"], shape=[M, N])
    add_node(nodes, "out2", "Relu", inputs=["add2"], shape=[M, N])

    return {
        "name": "two_branch",
        "inputs": ["A", "B1", "bias1", "B2", "bias2"],
        "outputs": ["out1", "out2"],
        "nodes": nodes,
    }


def build_chain_relu(M: int, K: int, N: int, relu_repeat: int) -> Dict:
    # out = relu(relu(...relu(matmul(A, B)+bias)))
    nodes: List[Dict] = []
    add_node(nodes, "A", "Input", shape=[M, K])
    add_node(nodes, "B", "Input", shape=[K, N])
    add_node(nodes, "bias", "Input", shape=[N])

    add_node(nodes, "mm", "MatMul", inputs=["A", "B"], shape=[M, N])
    add_node(nodes, "add", "AddBias", inputs=["mm", "bias"], shape=[M, N])

    last = "add"
    for i in range(relu_repeat):
        name = f"relu{i + 1}"
        add_node(nodes, name, "Relu", inputs=[last], shape=[M, N])
        last = name

    return {
        "name": f"chain_relu_r{relu_repeat}",
        "inputs": ["A", "B", "bias"],
        "outputs": [last],
        "nodes": nodes,
    }


def build_graph(args) -> Dict:
    model = args.model

    if model == "linear":
        return build_linear(args.M, args.K, args.N)
    if model == "linear_relu":
        return build_linear_relu(args.M, args.K, args.N)
    if model == "mlp2":
        return build_mlp2(args.M, args.K, args.H, args.N)
    if model == "two_branch":
        return build_two_branch(args.M, args.K, args.N)
    if model == "chain_relu":
        return build_chain_relu(args.M, args.K, args.N, args.relu_repeat)

    raise ValueError(f"unsupported model: {model}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export toy graphs for MiniGraph AI Compiler")
    ap.add_argument(
        "--model",
        choices=["linear", "linear_relu", "mlp2", "two_branch", "chain_relu"],
        default="linear_relu",
        help="graph template to export",
    )
    ap.add_argument("--out", default="graphs/demo.json")
    ap.add_argument("--M", type=int, default=64, help="batch / rows of A")
    ap.add_argument("--K", type=int, default=64, help="inner dim of first matmul")
    ap.add_argument("--N", type=int, default=64, help="output dim")
    ap.add_argument("--H", type=int, default=128, help="hidden dim for mlp2")
    ap.add_argument("--relu-repeat", type=int, default=3, help="used by chain_relu")

    args = ap.parse_args()

    graph = build_graph(args)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2)

    print(f"wrote graph to {args.out}")
    print(f"model={graph['name']}, inputs={graph['inputs']}, outputs={graph['outputs']}, nodes={len(graph['nodes'])}")


if __name__ == "__main__":
    main()