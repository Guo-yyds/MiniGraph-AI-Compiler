# 1) 生成 demo graph
python3 python/export_graph.py \
--out graphs/demo.json \
--M 128 \
--N 128 \
--K 128

# 2) build
mkdir -p build && cd build
cmake .. && make -j

# 3) run
./minigraph ../graphs/demo.json