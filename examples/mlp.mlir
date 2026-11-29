// 两层 int8 MLP:x[1,640] -> relu(requant(x·W1)) [1,960] -> requant(h·W2) [1,320]
// 标准 MLIR:func + linalg.matmul;linalg 没有重量化,所以用 tsp.requant 补上
func.func @mlp(%x: tensor<1x640xi8>, %w1: tensor<640x960xi8>, %w2: tensor<960x320xi8>) -> tensor<1x320xi8> {
  %c0 = arith.constant 0 : i32
  %e1 = tensor.empty() : tensor<1x960xi32>
  %z1 = linalg.fill ins(%c0 : i32) outs(%e1 : tensor<1x960xi32>) -> tensor<1x960xi32>
  %a1 = linalg.matmul ins(%x, %w1 : tensor<1x640xi8>, tensor<640x960xi8>) outs(%z1 : tensor<1x960xi32>) -> tensor<1x960xi32>
  %h = "tsp.requant"(%a1) <{scale = 5.0e-04 : f64, relu}> : (tensor<1x960xi32>) -> tensor<1x960xi8>
  %e2 = tensor.empty() : tensor<1x320xi32>
  %z2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<1x320xi32>) -> tensor<1x320xi32>
  %a2 = linalg.matmul ins(%h, %w2 : tensor<1x960xi8>, tensor<960x320xi8>) outs(%z2 : tensor<1x320xi32>) -> tensor<1x320xi32>
  %y = "tsp.requant"(%a2) <{scale = 1.0e-03 : f64}> : (tensor<1x320xi32>) -> tensor<1x320xi8>
  func.return %y : tensor<1x320xi8>
}
