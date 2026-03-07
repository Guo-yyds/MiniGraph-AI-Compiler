# MiniGraph AI Compiler

深度学习 图编译器

路线：
1. Python 定义计算图
2. 导出JSON
3. C++ 解析 & 构建 Graph IR
4. 优化Pass （DCE + 算子融合）
5. 生成 C++ Kernel
6. Runtime 执行

- 添加类型推导
- 添加解释执行 vs 编译执行
- 添加pass manager
- 输入json 支持更复杂模型
