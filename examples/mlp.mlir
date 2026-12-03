// 两层 int8 MLP:x[1,640] -> h = relu(requant(x·W1)) [1,960] -> y = requant(h·W2) [1,320]
// 标准 MLIR:func + linalg.matmul;linalg 没有重量化,所以用 tsp.requant 补上
// 逐行讲解、编译结果和逐拍时间线见 docs/mlp_walkthrough.md
//
// 三个参数都由 host 在运行前写进片上 SRAM:linalg.matmul 的第二个操作数(w1、w2)是权重,x 是输入激活
func.func @mlp(%x: tensor<1x640xi8>, %w1: tensor<640x960xi8>, %w2: tensor<960x320xi8>) -> tensor<1x320xi8> {
  // 标准 MLIR 的写法:linalg.matmul 把结果累加进 outs,所以先准备一个全 0 的 i32 张量。
  // tspc 的编译器和参考实现都跳过这三行(MXM 的第一次矩阵向量乘本来就从 0 开始累加)
  %c0 = arith.constant 0 : i32
  %e1 = tensor.empty() : tensor<1x960xi32>
  %z1 = linalg.fill ins(%c0 : i32) outs(%e1 : tensor<1x960xi32>) -> tensor<1x960xi32>
  // 第一层:i8 × i8,按 i32 累加。K = 640 切成 2 个 320 的 tile,N = 960 切成 3 个,
  // 共 6 个 320×320 的权重 tile,按输出列分给 plane 0、1(西侧)和 plane 2(东侧)
  %a1 = linalg.matmul ins(%x, %w1 : tensor<1x640xi8>, tensor<640x960xi8>) outs(%z1 : tensor<1x960xi32>) -> tensor<1x960xi32>
  // 重量化:h = clip(max(0, rint(a1 · 0.0005)), -128, 127);relu 不带值,是个开关。
  // 必须紧跟在 linalg.matmul 后面:编译器把两者合成一步,i32 的 %a1 不落 SRAM,从 MXM 经 stream 直接进 VXM
  %h = "tsp.requant"(%a1) <{scale = 5.0e-04 : f64, relu}> : (tensor<1x960xi32>) -> tensor<1x960xi8>
  %e2 = tensor.empty() : tensor<1x320xi32>
  %z2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<1x320xi32>) -> tensor<1x320xi32>
  // 第二层:K = 960 切成 3 个 tile,N = 320 只有 1 个;3 个权重 tile 都在 plane 3(东侧),沿 K 依次累加
  %a2 = linalg.matmul ins(%h, %w2 : tensor<1x960xi8>, tensor<960x320xi8>) outs(%z2 : tensor<1x320xi32>) -> tensor<1x320xi32>
  // 输出层不加 relu:y = clip(rint(a2 · 0.001), -128, 127)
  %y = "tsp.requant"(%a2) <{scale = 1.0e-03 : f64}> : (tensor<1x320xi32>) -> tensor<1x320xi8>
  func.return %y : tensor<1x320xi8>
}
